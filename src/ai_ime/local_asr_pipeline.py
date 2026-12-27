"""L3 Pure In-Memory HTTP Speech-to-Text Service Pipeline & Local Service Health Probe.

Constitutional Layer: L3 (Concrete Local ASR Service Pipeline — imports ONLY `engine_contract`, `faithful_polisher`, `audio_capture`, `foundation`).
Zero embedded MLX or heavyweight model weights: streams 16kHz in-memory PCM16 WAV buffers directly to the user's local ASR HTTP daemon.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import threading
import time
from typing import Any, Callable

import numpy as np

from ai_ime.audio_capture import TARGET_ASR_SAMPLE_RATE, list_input_audio_devices
from ai_ime.engine_contract import EngineSession, EngineTranscriptResult, SpeechEngine
from ai_ime.faithful_polisher import FaithfulPolisher
from ai_ime.foundation import (
    AppConfig,
    ConfigStore,
    EndpointHttpPool,
    EndpointUrlError,
    SHARED_HTTP_POOL,
    encode_pcm16_wav_bytes,
    normalize_http_endpoint_url,
)

logger = logging.getLogger(__name__)


class ASRServiceUnavailableError(RuntimeError):
    """Raised when the configured local ASR HTTP service cannot be reached or returns an error."""


@dataclass(frozen=True)
class LocalEnvironmentReport:
    """Diagnostic health snapshot for Settings window live check and `--doctor` CLI."""

    asr_endpoint_valid: bool
    asr_reachable: bool
    asr_latency_ms: float | None
    discovered_asr_models: list[str]
    llm_endpoint_valid: bool
    llm_reachable: bool
    llm_latency_ms: float | None
    discovered_llm_models: list[str]
    input_audio_devices: list[str]
    detail_message: str


def _probe_single_service(
    raw_base_url: str,
    api_key: str,
    pool: EndpointHttpPool,
) -> tuple[bool, bool, float | None, list[str], str]:
    """Return `(url_valid, reachable, latency_ms, discovered_models, error_msg)` for an HTTP service."""
    try:
        safe_base = normalize_http_endpoint_url(raw_base_url)
    except EndpointUrlError as exc:
        return False, False, None, [], str(exc)

    headers = {"Authorization": f"Bearer {api_key.strip()}"} if api_key.strip() else None
    models_url = f"{safe_base}/models" if safe_base.endswith("/v1") else f"{safe_base}/v1/models"

    t0 = time.perf_counter()
    try:
        payload = pool.get_json(models_url, headers=headers, timeout_sec=1.5)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        loaded_models: list[str] = []
        other_models: list[str] = []
        items = payload.get("data")
        if isinstance(items, list):
            for entry in items:
                if isinstance(entry, dict) and entry.get("id"):
                    mid = str(entry["id"])
                    st = entry.get("status")
                    st_val = str(st.get("value") or "") if isinstance(st, dict) else ""
                    if st_val == "loaded":
                        loaded_models.append(mid)
                    else:
                        other_models.append(mid)
        return True, True, latency_ms, loaded_models + other_models, ""
    except Exception as exc:
        resp_obj = getattr(exc, "response", None)
        status_code = getattr(resp_obj, "status_code", None)
        if status_code in (401, 403):
            return True, False, None, [], "auth_failed"
        # Fallback check on `/health` if server doesn't expose `/v1/models`
        root_base = safe_base[:-3] if safe_base.endswith("/v1") else safe_base
        health_url = f"{root_base}/health"
        try:
            t1 = time.perf_counter()
            h_payload = pool.get_json(health_url, headers=headers, timeout_sec=1.2)
            latency_ms = round((time.perf_counter() - t1) * 1000.0, 1)
            models = [str(h_payload["model"])] if h_payload.get("model") else []
            return True, True, latency_ms, models, ""
        except Exception:
            # Fallback TCP/HTTP liveness check on root `/` for lightweight C++ servers (e.g. whisper.cpp `whisper-server`)
            try:
                t2 = time.perf_counter()
                resp = pool.get_client().get(f"{root_base}/", headers=headers, timeout=1.0)
                if resp.status_code < 500:
                    latency_ms = round((time.perf_counter() - t2) * 1000.0, 1)
                    return True, True, latency_ms, [], ""
            except Exception:
                pass
            return True, False, None, [], "unreachable"


def probe_local_environment(
    cfg: AppConfig,
    http_pool: EndpointHttpPool | None = None,
) -> LocalEnvironmentReport:
    """Run a non-destructive health check of local ASR service, local LLM polish service, and microphones."""
    pool = http_pool or SHARED_HTTP_POOL
    mics = list_input_audio_devices()

    asr_valid, asr_ok, asr_ms, asr_models, asr_err = _probe_single_service(
        cfg.local.asr_base_url,
        cfg.local.asr_api_key,
        pool,
    )
    polish_configured = cfg.enable_semantic_polish and cfg.local.has_llm_configured()
    if polish_configured:
        llm_valid, llm_ok, llm_ms, llm_models, llm_err = _probe_single_service(
            cfg.local.llm_base_url,
            cfg.local.llm_api_key,
            pool,
        )
    else:
        llm_valid, llm_ok, llm_ms, llm_models, llm_err = True, False, None, [], "unconfigured"

    if not asr_valid:
        msg = f"语音服务地址无效：{asr_err}"
    elif asr_err == "auth_failed":
        msg = "语音服务 API Key 不匹配"
    elif llm_err == "auth_failed" and polish_configured:
        msg = "润色服务 API Key 不匹配"
    elif not llm_valid and polish_configured:
        msg = f"润色服务地址无效：{llm_err}"
    elif asr_ok and not polish_configured:
        msg = f"语音服务在线 ({asr_ms} ms) · 润色未配置（直出识别文本）"
    elif asr_ok and llm_ok:
        msg = f"语音服务在线 ({asr_ms} ms) · 润色服务在线 ({llm_ms} ms)"
    elif asr_ok and not llm_ok:
        msg = f"语音服务在线 ({asr_ms} ms) · 润色服务未连接（将直出识别文本）"
    elif not asr_ok and llm_ok:
        msg = f"语音服务未连接 · 润色服务在线 ({llm_ms} ms)"
    else:
        msg = "语音服务未连接"

    return LocalEnvironmentReport(
        asr_endpoint_valid=asr_valid,
        asr_reachable=asr_ok,
        asr_latency_ms=asr_ms,
        discovered_asr_models=asr_models,
        llm_endpoint_valid=llm_valid,
        llm_reachable=llm_ok,
        llm_latency_ms=llm_ms,
        discovered_llm_models=llm_models,
        input_audio_devices=mics,
        detail_message=msg,
    )


def build_local_asr_choices(
    cfg: AppConfig,
    http_pool: EndpointHttpPool | None = None,
) -> list[str]:
    """Fetch live ASR model IDs strictly from the ASR server's `/v1/models` endpoint (zero hardcoded presets)."""
    pool = http_pool or SHARED_HTTP_POOL
    _, asr_ok, _, discovered, _ = _probe_single_service(
        cfg.local.asr_base_url,
        cfg.local.asr_api_key,
        pool,
    )
    if asr_ok and discovered:
        return list(dict.fromkeys(m.strip() for m in discovered if m.strip()))
    curr = cfg.local.asr_model.strip()
    return [curr] if curr else []


def build_local_llm_choices(
    cfg: AppConfig,
    http_pool: EndpointHttpPool | None = None,
) -> list[str]:
    """Fetch live LLM model IDs strictly from the LLM server's `/v1/models` endpoint (zero hardcoded presets)."""
    if not cfg.local.has_llm_configured():
        return []
    pool = http_pool or SHARED_HTTP_POOL
    _, llm_ok, _, discovered, _ = _probe_single_service(
        cfg.local.llm_base_url,
        cfg.local.llm_api_key,
        pool,
    )
    if llm_ok and discovered:
        return list(dict.fromkeys(m.strip() for m in discovered if m.strip()))
    curr = cfg.local.llm_model.strip()
    return [curr] if curr else []


class _LocalASRUtteranceSession(EngineSession):
    """Single-utterance pure in-memory 16kHz audio collector & cancellable HTTP transcription/polish session."""

    def __init__(
        self,
        pipeline: LocalASRPipeline,
        cfg_snapshot: AppConfig,
    ) -> None:
        self._pipeline = pipeline
        self._cfg = cfg_snapshot
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._aborted = False
        self._cancel_evt = threading.Event()
        self._on_stage_change: Callable[[str], None] | None = None

    def set_stage_listener(self, callback: Callable[[str], None] | None) -> None:
        self._on_stage_change = callback

    def push_audio_16k(self, samples_16k: Any) -> None:
        arr = np.asarray(samples_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        with self._lock:
            if not self._aborted:
                self._chunks.append(arr.copy())

    def abort(self) -> None:
        self._cancel_evt.set()
        with self._lock:
            self._aborted = True
            self._chunks.clear()

    def finish(self) -> EngineTranscriptResult:
        with self._lock:
            if self._aborted or self._cancel_evt.is_set() or not self._chunks:
                self._chunks.clear()
                return EngineTranscriptResult(
                    raw_transcript="",
                    final_text="",
                    detected_language="",
                    asr_elapsed_ms=0.0,
                    polish_elapsed_ms=0.0,
                    polish_outcome="empty",
                    audio_duration_sec=0.0,
                )
            waveform = np.concatenate(self._chunks).astype(np.float32, copy=False)
            self._chunks.clear()

        duration_sec = float(waveform.size) / float(TARGET_ASR_SAMPLE_RATE)
        # Filter accidental ultra-short clicks (< 120 ms)
        if duration_sec < 0.12:
            return EngineTranscriptResult(
                raw_transcript="",
                final_text="",
                detected_language="",
                asr_elapsed_ms=0.0,
                polish_elapsed_ms=0.0,
                polish_outcome="empty",
                audio_duration_sec=duration_sec,
            )

        return self._pipeline.transcribe_and_polish_waveform(
            waveform=waveform,
            audio_duration_sec=duration_sec,
            cfg=self._cfg,
            cancel_event=self._cancel_evt,
            on_stage_change=self._on_stage_change,
        )


class LocalASRPipeline(SpeechEngine):
    """Lightweight HTTP Speech-to-Text + FaithfulPolisher pipeline (zero embedded MLX weights)."""

    def __init__(
        self,
        store: ConfigStore,
        *,
        polisher: FaithfulPolisher | None = None,
        http_pool: EndpointHttpPool | None = None,
    ) -> None:
        self._store = store
        self._pool = http_pool or SHARED_HTTP_POOL
        self._polisher = polisher or FaithfulPolisher(http_pool=self._pool)

    def create_session(self) -> EngineSession:
        return _LocalASRUtteranceSession(pipeline=self, cfg_snapshot=self._store.config)

    def transcribe_and_polish_waveform(
        self,
        *,
        waveform: np.ndarray,
        audio_duration_sec: float,
        cfg: AppConfig,
        cancel_event: threading.Event | None = None,
        on_stage_change: Callable[[str], None] | None = None,
    ) -> EngineTranscriptResult:
        if cancel_event is not None and cancel_event.is_set():
            return EngineTranscriptResult(
                raw_transcript="",
                final_text="",
                detected_language="",
                asr_elapsed_ms=0.0,
                polish_elapsed_ms=0.0,
                polish_outcome="cancelled",
                audio_duration_sec=audio_duration_sec,
            )
        t_asr_start = time.perf_counter()
        safe_base = normalize_http_endpoint_url(cfg.local.asr_base_url)
        transcribe_url = (
            f"{safe_base}/audio/transcriptions"
            if safe_base.endswith("/v1")
            else f"{safe_base}/v1/audio/transcriptions"
        )

        # Encode pure in-memory 16kHz PCM16 WAV (zero temporary disk files on client)
        wav_bytes = encode_pcm16_wav_bytes(waveform, sample_rate=TARGET_ASR_SAMPLE_RATE)

        form_data: dict[str, str] = {
            "response_format": "json",
        }
        if cfg.local.asr_model.strip():
            form_data["model"] = cfg.local.asr_model.strip()
        normalized_hw = ", ".join(
            part.strip()
            for part in re.split(r"[\n,，;；]+", cfg.local.hotwords)
            if part.strip()
        )
        if normalized_hw:
            form_data["prompt"] = normalized_hw

        headers: dict[str, str] = {}
        if cfg.local.asr_api_key.strip():
            headers["Authorization"] = f"Bearer {cfg.local.asr_api_key.strip()}"

        # Scale ASR HTTP read timeout smoothly up to 3 minutes for 20-minute long speeches
        asr_timeout_sec = max(12.0, min(180.0, 8.0 + audio_duration_sec * 0.30))

        try:
            asr_payload = self._pool.post_multipart_json(
                transcribe_url,
                files={"file": ("speech.wav", wav_bytes, "audio/wav")},
                data=form_data,
                headers=headers or None,
                timeout_sec=asr_timeout_sec,
            )
        except Exception as exc:
            resp_obj = getattr(exc, "response", None)
            if getattr(resp_obj, "status_code", None) in (401, 403):
                raise ASRServiceUnavailableError("语音服务 API Key 不匹配") from exc
            raise ASRServiceUnavailableError("未连接语音识别服务") from exc

        asr_ms = (time.perf_counter() - t_asr_start) * 1000.0
        raw_text = str(asr_payload.get("text", "") or "").strip()
        # Clean optional raw GGUF Qwen3-ASR prefix token if an older C++ runtime emits `language Chinese <asr_text>...`
        raw_text = re.sub(r"^language\s+[A-Za-z]+\s*(?:<asr_text>)?\s*", "", raw_text).strip()
        detected_lang = str(asr_payload.get("language", "") or "")

        if cancel_event is not None and cancel_event.is_set():
            return EngineTranscriptResult(
                raw_transcript=raw_text,
                final_text="",
                detected_language=detected_lang,
                asr_elapsed_ms=asr_ms,
                polish_elapsed_ms=0.0,
                polish_outcome="cancelled",
                audio_duration_sec=audio_duration_sec,
            )

        if not raw_text:
            return EngineTranscriptResult(
                raw_transcript="",
                final_text="",
                detected_language=detected_lang,
                asr_elapsed_ms=asr_ms,
                polish_elapsed_ms=0.0,
                polish_outcome="empty",
                audio_duration_sec=audio_duration_sec,
            )

        if (
            on_stage_change is not None
            and cfg.enable_semantic_polish
            and cfg.local.has_llm_configured()
        ):
            try:
                on_stage_change("polish")
            except Exception:
                pass

        polish_res = self._polisher.polish(raw_text, cfg, cancel_event=cancel_event)
        logger.info(
            "Dictation %.1fs audio | asr=%.0fms (%d chars) | polish=%s (%.0fms, attempts=%d)",
            audio_duration_sec,
            asr_ms,
            len(raw_text),
            polish_res.outcome,
            polish_res.elapsed_ms,
            polish_res.attempts,
        )
        return EngineTranscriptResult(
            raw_transcript=raw_text,
            final_text=polish_res.text,
            detected_language=detected_lang,
            asr_elapsed_ms=asr_ms,
            polish_elapsed_ms=polish_res.elapsed_ms,
            polish_outcome=polish_res.outcome,
            audio_duration_sec=audio_duration_sec,
        )

    def release_resources(self) -> None:
        return
