"""L2 Dictation Session Orchestration Controller.

Constitutional Layer: L2 (Unique Orchestration Hub — STRICTLY ZERO imports of L1 UI modules).
Coordinates global hotkey signals, editable focus guard & origin anchor pinning, in-memory audio capture,
on-device MLX recognition + loopback faithful polish, and zero-backspace atomic clipboard injection.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time
from typing import Callable

from ai_ime.atomic_injector import AtomicTextInjector
from ai_ime.audio_capture import InMemoryAudioCapture
from ai_ime.engine_contract import EngineSession, EngineTranscriptResult, SpeechEngine
from ai_ime.focus_inspector import (
    DeliveryDecision,
    FocusInspection,
    check_accessibility_trusted,
    inspect_focused_target,
    is_origin_frontmost,
    resolve_delivery_target,
)
from ai_ime.foundation import ConfigStore
from ai_ime.hotkey_monitor import HotkeyAction, HotkeyMonitor
from ai_ime.local_asr_pipeline import ASRServiceUnavailableError, LocalASRPipeline

logger = logging.getLogger(__name__)

MAX_HISTORY_ITEMS = 10


@dataclass(frozen=True)
class SessionTelemetryRecord:
    """End-to-end execution timing record of one completed dictation session (used by Stage 5 Flight Recorder)."""

    focus_probe_ms: float
    audio_duration_sec: float
    asr_elapsed_ms: float
    polish_elapsed_ms: float
    delivery_elapsed_ms: float
    total_post_stop_ms: float
    polish_outcome: str
    delivery_route: str  # 'atomic_paste' | 'clipboard_fallback'


@dataclass
class ControllerCallbacks:
    """Abstract UI event sink injected by L1 MenuBarHost so L2 never imports any L1 module."""

    on_recording_started: Callable[[str], None] = lambda _origin_app: None
    on_processing_started: Callable[[], None] = lambda: None
    on_processing_stage: Callable[[str], None] = lambda _stage: None
    on_session_idle: Callable[[], None] = lambda: None
    on_audio_level: Callable[[float], None] = lambda _level: None
    on_origin_lock_changed: Callable[[str, bool], None] = lambda _app, _switched_away: None
    on_toast: Callable[[str, str, bool], None] = lambda _badge, _msg, _warn: None
    on_history_updated: Callable[[list[tuple[str, str]]], None] = lambda _items: None
    on_missing_model: Callable[[str], None] = lambda _reason: None
    on_sound_cue: Callable[[str], None] = lambda _cue_name: None
    on_telemetry: Callable[[SessionTelemetryRecord], None] = lambda _rec: None


class SessionController:
    """Thread-safe central coordinator for pure on-device voice dictation sessions."""

    def __init__(
        self,
        store: ConfigStore,
        callbacks: ControllerCallbacks | None = None,
        *,
        engine: SpeechEngine | None = None,
        audio_capture: InMemoryAudioCapture | None = None,
        hotkey_monitor: HotkeyMonitor | None = None,
        injector: AtomicTextInjector | None = None,
        focus_inspector_fn: Callable[[], FocusInspection] = inspect_focused_target,
        delivery_resolver_fn: Callable[..., DeliveryDecision] = resolve_delivery_target,
        origin_frontmost_fn: Callable[[FocusInspection], bool] = is_origin_frontmost,
        ax_trust_checker_fn: Callable[[bool], bool] = check_accessibility_trusted,
    ) -> None:
        self._store = store
        self._cb = callbacks or ControllerCallbacks()
        self._focus_inspector_fn = focus_inspector_fn
        self._delivery_resolver_fn = delivery_resolver_fn
        self._origin_frontmost_fn = origin_frontmost_fn
        self._ax_trust_checker_fn = ax_trust_checker_fn

        self._engine: SpeechEngine = engine or LocalASRPipeline(store=store)
        self._injector = injector or AtomicTextInjector()
        self._audio = audio_capture or InMemoryAudioCapture(
            on_resampled_chunk=self._on_audio_chunk_16k,
            on_level=self._cb.on_audio_level,
        )
        self._hotkey = hotkey_monitor or HotkeyMonitor(
            config=store.config.hotkey,
            on_action=self.handle_hotkey_action,
        )

        self._lock = threading.RLock()
        self._state: str = "idle"  # 'idle' | 'recording' | 'processing'
        self._session_gen: int = 0
        self._active_session: EngineSession | None = None
        self._origin_focus: FocusInspection | None = None
        self._last_focus_probe_ms: float = 0.0
        self._switched_away_flag: bool = False
        self._poll_stop_evt = threading.Event()
        self._history: list[tuple[str, str]] = []

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._state != "idle"

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def history(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._history)

    def start_background_monitors(self) -> str:
        return self._hotkey.start()

    def refresh_hotkey_backend(self, *, force_restart: bool = False) -> str:
        """Upgrade or recreate hotkey listener live to Quartz CGEventTap once macOS Accessibility is authorized."""
        upgrade_fn = getattr(self._hotkey, "upgrade_to_event_tap_if_needed", None)
        if callable(upgrade_fn):
            try:
                return str(upgrade_fn(force_restart=force_restart))
            except TypeError:
                return str(upgrade_fn())
        return str(getattr(self._hotkey, "backend", "unknown"))

    def reload_hotkey_config(self) -> None:
        self._hotkey.update_config(self._store.config.hotkey)

    def shutdown(self) -> None:
        self.cancel_active_session(silent=True)
        self._hotkey.stop()
        self._engine.release_resources()

    def toggle_from_ui(self) -> None:
        """Start or stop dictation via Menu Bar item or HUD click."""
        with self._lock:
            currently_recording = self._state == "recording"
        if currently_recording:
            self._hotkey.notify_processing_started()
            self.stop_and_finalize_async()
        else:
            self.start_recording()

    def cancel_from_ui(self) -> None:
        self._hotkey.notify_external_stop()
        self.cancel_active_session(silent=False)

    def handle_hotkey_action(self, action: HotkeyAction) -> None:
        if action == HotkeyAction.START:
            self.start_recording()
        elif action == HotkeyAction.STOP:
            self.stop_and_finalize_async()
        elif action == HotkeyAction.CANCEL:
            self.cancel_active_session(silent=False)

    def start_recording(self) -> bool:
        with self._lock:
            if self._state != "idle":
                return False

            cfg = self._store.config
            if not self._ax_trust_checker_fn(False):
                self._hotkey.notify_start_rejected()
                self._cb.on_toast("缺少辅助功能权限", "", True)
                return False

            self.refresh_hotkey_backend()

            if not cfg.local.is_asr_url_valid():
                self._hotkey.notify_start_rejected()
                self._cb.on_toast("语音服务地址无效", "", True)
                self._cb.on_missing_model("invalid_asr_service_url")
                return False

            t_focus0 = time.perf_counter()
            focus = self._focus_inspector_fn()
            self._last_focus_probe_ms = (time.perf_counter() - t_focus0) * 1000.0

            if cfg.require_editable_focus and not focus.is_editable:
                self._hotkey.notify_start_rejected()
                self._cb.on_toast("未聚焦在可输入框", "", False)
                return False

            session = self._engine.create_session()
            self._session_gen += 1
            self._active_session = session
            self._origin_focus = focus
            self._switched_away_flag = False
            self._state = "recording"

            try:
                self._audio.start(cfg)
            except Exception as exc:
                self._active_session = None
                self._origin_focus = None
                self._state = "idle"
                session.abort()
                self._hotkey.notify_start_rejected()
                logger.error("Failed to open microphone stream: %s", exc)
                self._cb.on_toast("麦克风开启失败", "请检查麦克风权限或音频设备", True)
                return False

            self._poll_stop_evt.clear()
            if cfg.focus_lock_mode == "lock_origin" and focus.pid > 0:
                threading.Thread(
                    target=self._poll_cross_window_switch_loop,
                    args=(focus,),
                    name="ai-ime-focus-watch",
                    daemon=True,
                ).start()

        if cfg.play_sound_cues:
            self._cb.on_sound_cue("start")
        self._cb.on_recording_started(focus.app_name or "当前应用")
        return True

    def _poll_cross_window_switch_loop(self, origin: FocusInspection) -> None:
        while not self._poll_stop_evt.wait(timeout=0.22):
            with self._lock:
                if self._state != "recording":
                    return
            switched = not self._origin_frontmost_fn(origin)
            if switched != self._switched_away_flag:
                self._switched_away_flag = switched
                self._cb.on_origin_lock_changed(origin.app_name or "原窗口", switched)

    def _on_audio_chunk_16k(self, chunk_16k) -> None:
        with self._lock:
            sess = self._active_session if self._state == "recording" else None
        if sess is not None:
            sess.push_audio_16k(chunk_16k)

    def cancel_active_session(self, *, silent: bool = False) -> None:
        """Immediately cancel either active microphone recording OR in-flight ASR/LLM processing."""
        with self._lock:
            if self._state not in ("recording", "processing"):
                return
            was_recording = self._state == "recording"
            self._state = "idle"
            self._session_gen += 1
            self._poll_stop_evt.set()
            sess = self._active_session
            self._active_session = None
            self._origin_focus = None

        notify_idle = getattr(self._hotkey, "notify_session_idle", None)
        if callable(notify_idle):
            notify_idle()
        self._hotkey.notify_external_stop()

        if was_recording:
            self._audio.cancel()
        if sess is not None:
            sess.abort()
        self._cb.on_session_idle()
        if not silent:
            if self._store.config.play_sound_cues:
                self._cb.on_sound_cue("cancel")
            self._cb.on_toast("已取消", "", False)

    def stop_and_finalize_async(self, *, synchronous: bool = False) -> None:
        with self._lock:
            if self._state != "recording":
                return
            self._state = "processing"
            my_gen = self._session_gen
            self._poll_stop_evt.set()
            sess = self._active_session
            origin = self._origin_focus
            focus_probe_ms = self._last_focus_probe_ms
            self._origin_focus = None

        notify_proc = getattr(self._hotkey, "notify_processing_started", None)
        if callable(notify_proc):
            notify_proc()

        # Release microphone hardware handle IMMEDIATELY upon stop before ASR/LLM inference!
        t_stop0 = time.perf_counter()
        self._audio.stop()
        self._cb.on_processing_started()

        def _on_stage(stage_name: str) -> None:
            with self._lock:
                if self._session_gen != my_gen or self._state != "processing":
                    return
            self._cb.on_processing_stage(stage_name)

        def _finalize_worker() -> None:
            try:
                if sess is None:
                    return
                stage_setter = getattr(sess, "set_stage_listener", None)
                if callable(stage_setter):
                    stage_setter(_on_stage)
                res = sess.finish()
                with self._lock:
                    if self._session_gen != my_gen or self._state != "processing":
                        return
                if res.polish_outcome == "cancelled":
                    return
                self._deliver_result(
                    res=res,
                    origin=origin,
                    focus_probe_ms=focus_probe_ms,
                    t_stop0=t_stop0,
                )
            except ASRServiceUnavailableError as exc:
                with self._lock:
                    still_mine = self._session_gen == my_gen and self._state == "processing"
                if still_mine:
                    logger.warning("Local ASR HTTP service error: %s", exc)
                    self._cb.on_toast(str(exc), "", True)
            except Exception:
                with self._lock:
                    still_mine = self._session_gen == my_gen and self._state == "processing"
                if still_mine:
                    logger.exception("Dictation finalize pipeline failed")
                    self._cb.on_toast("语音识别异常", "", True)
            finally:
                became_idle = False
                with self._lock:
                    if self._session_gen == my_gen:
                        self._active_session = None
                        self._state = "idle"
                        became_idle = True
                if became_idle:
                    notify_idle_fn = getattr(self._hotkey, "notify_session_idle", None)
                    if callable(notify_idle_fn):
                        notify_idle_fn()
                    self._cb.on_session_idle()

        if synchronous:
            _finalize_worker()
        else:
            threading.Thread(
                target=_finalize_worker,
                name="ai-ime-finalize",
                daemon=True,
            ).start()

    def _deliver_result(
        self,
        *,
        res: EngineTranscriptResult,
        origin: FocusInspection | None,
        focus_probe_ms: float,
        t_stop0: float,
    ) -> None:
        text = (res.final_text or "").strip()
        if not text:
            self._cb.on_toast("未检测到有效语音", "", False)
            return

        cfg = self._store.config
        self._record_history(text)

        t_deliv0 = time.perf_counter()
        decision = self._delivery_resolver_fn(
            origin,
            cfg.focus_lock_mode,
            require_editable=cfg.require_editable_focus,
        )

        if decision.should_paste:
            self._injector.inject_text_atomically(
                text,
                restore_delay_ms=cfg.clipboard_restore_delay_ms,
            )
            route = "atomic_paste"
            if cfg.play_sound_cues:
                self._cb.on_sound_cue("done")
        else:
            # Constitution Article 2.4: NEVER blind-paste into stranger window if origin closed!
            self._injector.copy_text_persistently(text)
            route = "clipboard_fallback"
            self._cb.on_toast(
                "原窗口已关闭",
                "已存入剪贴板",
                True,
            )

        delivery_ms = (time.perf_counter() - t_deliv0) * 1000.0
        total_post_stop_ms = (time.perf_counter() - t_stop0) * 1000.0

        self._cb.on_telemetry(
            SessionTelemetryRecord(
                focus_probe_ms=round(focus_probe_ms, 2),
                audio_duration_sec=round(res.audio_duration_sec, 2),
                asr_elapsed_ms=round(res.asr_elapsed_ms, 2),
                polish_elapsed_ms=round(res.polish_elapsed_ms, 2),
                delivery_elapsed_ms=round(delivery_ms, 2),
                total_post_stop_ms=round(total_post_stop_ms, 2),
                polish_outcome=res.polish_outcome,
                delivery_route=route,
            )
        )

    def _record_history(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            self._history.insert(0, (stamp, text))
            del self._history[MAX_HISTORY_ITEMS:]
            snapshot = list(self._history)
        self._cb.on_history_updated(snapshot)
