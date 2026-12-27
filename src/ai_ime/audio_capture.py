"""L4 Native Sample-Rate In-Memory Audio Capture & Anti-Aliased 16kHz Resampler.

Constitutional Layer: L4 (Audio Hardware Primitive — imports ONLY `ai_ime.foundation`, `numpy`, `sounddevice`).
Strictly 100% in-memory: never creates or writes any audio file on disk.
"""

from __future__ import annotations

from functools import lru_cache
import logging
import math
import queue
import threading
from typing import Any, Callable

import numpy as np
import sounddevice as sd

from ai_ime.foundation import AppConfig

logger = logging.getLogger(__name__)

TARGET_ASR_SAMPLE_RATE = 16000


def list_input_audio_devices() -> list[str]:
    """Return human-readable names of available macOS audio input devices."""
    devices: list[str] = []
    try:
        for dev in sd.query_devices():
            if isinstance(dev, dict) and int(dev.get("max_input_channels", 0)) > 0:
                devices.append(str(dev.get("name", "Unknown Microphone")))
    except Exception as exc:
        logger.debug("Audio device query error: %s", exc)
    return devices


def query_native_input_sample_rate(default_sr: int = 48000) -> int:
    """Detect active input device's native hardware sample rate (e.g. AirPods 24kHz, Mac mic 48kHz)."""
    try:
        info = sd.query_devices(kind="input")
        if isinstance(info, dict):
            sr = int(round(float(info.get("default_samplerate", default_sr))))
            if sr >= 8000:
                return sr
    except Exception:
        pass
    return default_sr


@lru_cache(maxsize=16)
def _design_lowpass_fir(src_rate: int, dst_rate: int, num_taps: int = 95) -> np.ndarray:
    """Design a Kaiser-windowed sinc anti-aliasing low-pass FIR filter before decimation."""
    nyquist_src = 0.5 * float(src_rate)
    cutoff_hz = 0.44 * float(min(src_rate, dst_rate))
    norm_cutoff = cutoff_hz / nyquist_src  # Already equals 2 * cutoff_hz / src_rate

    half = (num_taps - 1) / 2.0
    n = np.arange(num_taps, dtype=np.float64) - half
    sinc = np.sinc(norm_cutoff * n)
    # Kaiser beta=6.0 window via I0 Bessel series for >60 dB stopband attenuation
    ratio = (n / half) if half > 0 else np.zeros_like(n)
    arg = 6.0 * np.sqrt(np.maximum(0.0, 1.0 - ratio * ratio))
    window = _bessel_i0(arg) / _bessel_i0(np.array([6.0], dtype=np.float64))[0]
    kernel = sinc * window
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def _bessel_i0(x: np.ndarray) -> np.ndarray:
    """Fast vectorized zeroth-order modified Bessel function I0(x)."""
    result = np.ones_like(x, dtype=np.float64)
    term = np.ones_like(x, dtype=np.float64)
    half_x_sq = 0.25 * (x * x)
    for k in range(1, 18):
        term = term * half_x_sq / float(k * k)
        result += term
    return result


def resample_to_16khz(samples: np.ndarray, src_rate: int) -> np.ndarray:
    """Anti-aliased low-pass resample from arbitrary native device rate (e.g. 24kHz / 48kHz) to 16kHz float32."""
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0 or src_rate <= 0:
        return np.empty(0, dtype=np.float32)
    if src_rate == TARGET_ASR_SAMPLE_RATE:
        return np.clip(mono, -1.0, 1.0)

    filtered = mono
    if src_rate > TARGET_ASR_SAMPLE_RATE and mono.size > 16:
        kernel = _design_lowpass_fir(src_rate, TARGET_ASR_SAMPLE_RATE)
        filtered = np.convolve(mono, kernel, mode="same").astype(np.float32)

    # Exact integer decimation path (e.g., 48000 -> 16000 is exact factor 3!)
    if src_rate % TARGET_ASR_SAMPLE_RATE == 0:
        factor = src_rate // TARGET_ASR_SAMPLE_RATE
        return np.clip(filtered[::factor], -1.0, 1.0).astype(np.float32)

    # Exact rational 3:2 path (e.g., AirPods 24000 -> 16000) or arbitrary rate linear interpolation
    step = float(src_rate) / float(TARGET_ASR_SAMPLE_RATE)
    out_len = max(1, int(filtered.size / step))
    src_positions = np.minimum(
        np.arange(out_len, dtype=np.float32) * np.float32(step),
        np.float32(filtered.size - 1),
    )
    idx_floor = np.floor(src_positions).astype(np.int64)
    idx_ceil = np.minimum(idx_floor + 1, filtered.size - 1)
    frac = src_positions - idx_floor.astype(np.float32)
    resampled = filtered[idx_floor] * (1.0 - frac) + filtered[idx_ceil] * frac
    return np.clip(resampled, -1.0, 1.0).astype(np.float32)


def compute_smoothed_level(frame: np.ndarray, prev_level: float = 0.0) -> float:
    """Map raw audio RMS energy onto a responsive [0.0, 1.0] perceptual waveform level."""
    if frame.size == 0:
        return prev_level * 0.7
    rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float32))))
    if rms <= 1e-5:
        instant = 0.0
    else:
        db = 20.0 * math.log10(max(rms, 1e-5))
        instant = max(0.0, min(1.0, (db + 48.0) / 38.0))
    alpha = 0.55 if instant >= prev_level else 0.28
    return float(prev_level * (1.0 - alpha) + instant * alpha)


class InMemoryAudioCapture:
    """Pure in-memory microphone capture session with guaranteed hardware handle release."""

    def __init__(
        self,
        on_resampled_chunk: Callable[[np.ndarray], None] | None = None,
        on_level: Callable[[float], None] | None = None,
        *,
        stream_factory: Callable[..., Any] | None = None,
        native_rate_probe: Callable[[], int] = query_native_input_sample_rate,
    ) -> None:
        self._on_resampled_chunk = on_resampled_chunk
        self._on_level = on_level
        self._stream_factory = stream_factory or sd.InputStream
        self._native_rate_probe = native_rate_probe

        self._lock = threading.RLock()
        self._raw_queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._resampled_frames: list[np.ndarray] = []
        self._stream: Any = None
        self._worker: threading.Thread | None = None
        self._native_sr: int = TARGET_ASR_SAMPLE_RATE
        self._running = False
        self._smoothed_level = 0.0

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def native_sample_rate(self) -> int:
        return self._native_sr

    def start(self, _cfg: AppConfig | None = None) -> int:
        """Open microphone at native device rate and start off-callback anti-aliased resampling worker."""
        with self._lock:
            if self._running:
                return self._native_sr

            self._resampled_frames.clear()
            self._smoothed_level = 0.0
            while not self._raw_queue.empty():
                try:
                    self._raw_queue.get_nowait()
                except queue.Empty:
                    break

            native_sr = self._native_rate_probe()
            self._native_sr = native_sr
            # ~40ms high-headroom blocksize prevents Bluetooth AirPods packet jitter drops
            blocksize = max(256, int(native_sr * 0.04))

            def _audio_callback(indata: np.ndarray, _frames: int, _time_info: Any, _status: Any) -> None:
                # Copy mono slice out of PortAudio buffer immediately; zero heavy math on real-time thread
                mono_copy = np.array(indata[:, 0], dtype=np.float32, copy=True)
                self._raw_queue.put_nowait(mono_copy)

            stream = self._stream_factory(
                samplerate=native_sr,
                channels=1,
                dtype="float32",
                blocksize=blocksize,
                callback=_audio_callback,
            )
            try:
                stream.start()
            except Exception:
                try:
                    stream.close()
                except Exception:
                    pass
                raise

            self._stream = stream
            self._running = True
            worker = threading.Thread(
                target=self._drain_loop,
                args=(native_sr,),
                name="ai-ime-audio-resample",
                daemon=True,
            )
            self._worker = worker
            worker.start()
            return native_sr

    def _drain_loop(self, src_rate: int) -> None:
        while True:
            item = self._raw_queue.get()
            if item is None:
                break
            self._smoothed_level = compute_smoothed_level(item, self._smoothed_level)
            if self._on_level is not None:
                try:
                    self._on_level(self._smoothed_level)
                except Exception:
                    pass

            chunk_16k = resample_to_16khz(item, src_rate)
            if chunk_16k.size > 0:
                with self._lock:
                    self._resampled_frames.append(chunk_16k)
                if self._on_resampled_chunk is not None:
                    try:
                        self._on_resampled_chunk(chunk_16k)
                    except Exception:
                        logger.debug("Resampled chunk callback error", exc_info=True)

    def stop(self) -> np.ndarray:
        """Immediately release microphone hardware handle, flush remaining frames, and return 16kHz float32 waveform."""
        self._close_hardware_stream()
        with self._lock:
            if not self._resampled_frames:
                return np.empty(0, dtype=np.float32)
            full_waveform = np.concatenate(self._resampled_frames).astype(np.float32, copy=False)
            self._resampled_frames.clear()
            return full_waveform

    def cancel(self) -> None:
        """Immediately release microphone hardware handle and wipe all in-memory audio buffers."""
        self._close_hardware_stream()
        with self._lock:
            self._resampled_frames.clear()

    def _close_hardware_stream(self) -> None:
        stream_to_close: Any = None
        worker_to_join: threading.Thread | None = None
        with self._lock:
            self._running = False
            stream_to_close = self._stream
            self._stream = None
            worker_to_join = self._worker
            self._worker = None

        if stream_to_close is not None:
            try:
                stream_to_close.stop()
            finally:
                try:
                    stream_to_close.close()
                except Exception:
                    pass

        self._raw_queue.put_nowait(None)
        if worker_to_join is not None and worker_to_join is not threading.current_thread():
            worker_to_join.join(timeout=1.0)
