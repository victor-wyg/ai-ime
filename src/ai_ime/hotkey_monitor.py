"""L4 Global Hotkey State Machine & Quartz EventTap Monitor (with auto-reenable & NSEvent fallback).

Constitutional Layer: L4 (Hardware Input Primitive — imports ONLY `ai_ime.foundation`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
import queue
import threading
import time
from typing import Any, Callable

from ai_ime.foundation import (
    FLAG_COMMAND,
    FLAG_CONTROL,
    FLAG_FN,
    FLAG_OPTION,
    FLAG_SHIFT,
    HotkeyConfig,
    KVK_ESCAPE,
    KVK_FN,
    KVK_LEFT_COMMAND,
    KVK_LEFT_CONTROL,
    KVK_LEFT_OPTION,
    KVK_LEFT_SHIFT,
    KVK_RIGHT_COMMAND,
    KVK_RIGHT_CONTROL,
    KVK_RIGHT_OPTION,
    KVK_RIGHT_SHIFT,
    KVK_SPACE,
)

logger = logging.getLogger(__name__)

MODIFIER_KEYCODES = frozenset(
    {
        KVK_RIGHT_COMMAND,
        KVK_LEFT_COMMAND,
        KVK_RIGHT_OPTION,
        KVK_LEFT_OPTION,
        KVK_RIGHT_SHIFT,
        KVK_LEFT_SHIFT,
        KVK_RIGHT_CONTROL,
        KVK_LEFT_CONTROL,
        KVK_FN,
    }
)

RelevantModifierMask = FLAG_SHIFT | FLAG_CONTROL | FLAG_OPTION | FLAG_COMMAND | FLAG_FN


class HotkeyAction(str, Enum):
    """Actions emitted by the deterministic global hotkey state machine."""

    START = "START"
    STOP = "STOP"
    CANCEL = "CANCEL"


@dataclass(frozen=True)
class ResolvedTriggerSpec:
    """Normalized physical trigger keycode + required modifier flags."""

    keycode: int
    modifiers: int
    is_modifier_only: bool


def resolve_trigger_spec(cfg: HotkeyConfig) -> ResolvedTriggerSpec:
    """Map user HotkeyConfig preset or custom keycode to a concrete physical trigger spec."""
    if cfg.preset == "right_cmd":
        return ResolvedTriggerSpec(KVK_RIGHT_COMMAND, FLAG_COMMAND, True)
    if cfg.preset == "right_option":
        return ResolvedTriggerSpec(KVK_RIGHT_OPTION, FLAG_OPTION, True)
    if cfg.preset == "fn":
        return ResolvedTriggerSpec(KVK_FN, FLAG_FN, True)
    if cfg.preset == "option_space":
        return ResolvedTriggerSpec(KVK_SPACE, FLAG_OPTION, False)
    if cfg.preset == "ctrl_space":
        return ResolvedTriggerSpec(KVK_SPACE, FLAG_CONTROL, False)

    is_mod = cfg.custom_keycode in MODIFIER_KEYCODES and cfg.custom_modifiers == 0
    mod_flag = 0
    if is_mod:
        if cfg.custom_keycode in (KVK_RIGHT_COMMAND, KVK_LEFT_COMMAND):
            mod_flag = FLAG_COMMAND
        elif cfg.custom_keycode in (KVK_RIGHT_OPTION, KVK_LEFT_OPTION):
            mod_flag = FLAG_OPTION
        elif cfg.custom_keycode == KVK_FN:
            mod_flag = FLAG_FN
        elif cfg.custom_keycode in (KVK_RIGHT_CONTROL, KVK_LEFT_CONTROL):
            mod_flag = FLAG_CONTROL
        elif cfg.custom_keycode in (KVK_RIGHT_SHIFT, KVK_LEFT_SHIFT):
            mod_flag = FLAG_SHIFT
    return ResolvedTriggerSpec(cfg.custom_keycode, cfg.custom_modifiers or mod_flag, is_mod)


class HotkeyStateMachine:
    """Pure deterministic state machine covering hold, toggle, and hybrid (<280ms tap / >=280ms hold) modes."""

    def __init__(self, config: HotkeyConfig) -> None:
        self._config = config
        self._spec = resolve_trigger_spec(config)
        self._trigger_physically_down = False
        self._rejected_until_release = False
        self._active_recording = False
        self._processing_cancellable = False
        self._latched_handsfree = False
        self._press_timestamp_sec: float = 0.0

    def update_config(self, config: HotkeyConfig) -> None:
        self._config = config
        self._spec = resolve_trigger_spec(config)
        self.reset()

    @property
    def is_recording(self) -> bool:
        return self._active_recording

    @property
    def is_cancellable(self) -> bool:
        """True whenever a session is actively recording OR running post-stop ASR/LLM processing."""
        return self._active_recording or self._processing_cancellable

    def reset(self) -> None:
        self._trigger_physically_down = False
        self._rejected_until_release = False
        self._active_recording = False
        self._processing_cancellable = False
        self._latched_handsfree = False
        self._press_timestamp_sec = 0.0

    def notify_start_rejected(self) -> None:
        """Called by SessionController when editable-focus guard blocks start; suppresses key auto-repeat."""
        self._active_recording = False
        self._processing_cancellable = False
        self._latched_handsfree = False
        if self._trigger_physically_down:
            self._rejected_until_release = True

    def notify_processing_started(self) -> None:
        """Keep Escape cancellation armed while ASR recognition and LLM polishing are running."""
        self._active_recording = False
        self._latched_handsfree = False
        self._processing_cancellable = True

    def notify_session_idle(self) -> None:
        """Disarm Escape interception as soon as session finishes or cancels back to idle."""
        self._active_recording = False
        self._processing_cancellable = False
        self._latched_handsfree = False

    def notify_external_stop(self) -> None:
        """Sync state machine when user stops or cancels via HUD button or menu bar."""
        self._active_recording = False
        self._processing_cancellable = False
        self._latched_handsfree = False
        if self._trigger_physically_down:
            self._rejected_until_release = True

    def on_flags_changed(self, keycode: int, flags: int, now_sec: float | None = None) -> HotkeyAction | None:
        """Process a modifier-key press/release event."""
        ts = time.monotonic() if now_sec is None else now_sec
        if not self._spec.is_modifier_only or keycode != self._spec.keycode:
            return None

        is_down = bool(flags & self._spec.modifiers)
        if is_down:
            # Ensure no extra unrelated modifier is simultaneously held when pressing a single-modifier hotkey
            extra_mods = (flags & RelevantModifierMask) & (~self._spec.modifiers)
            if extra_mods != 0 and not self._active_recording:
                return None
            return self._handle_trigger_down(ts)
        return self._handle_trigger_up(ts)

    def on_key_down(
        self,
        keycode: int,
        flags: int,
        *,
        is_autorepeat: bool = False,
        now_sec: float | None = None,
    ) -> HotkeyAction | None:
        """Process a regular key-down event (handles Esc cancel, modifier+key accidental chord cancel, and chord triggers)."""
        ts = time.monotonic() if now_sec is None else now_sec

        # 1. Pressing Escape during active recording OR post-stop processing ALWAYS cancels immediately
        if keycode == KVK_ESCAPE and (self._active_recording or self._processing_cancellable):
            self.reset()
            return HotkeyAction.CANCEL

        # 2. Accidental chord guard: user holds modifier hotkey (e.g. Right Cmd) + presses C/V/Tab -> abort recording!
        if (
            self._spec.is_modifier_only
            and self._trigger_physically_down
            and self._active_recording
            and keycode not in MODIFIER_KEYCODES
        ):
            self._active_recording = False
            self._latched_handsfree = False
            self._rejected_until_release = True
            return HotkeyAction.CANCEL

        # 3. Chord hotkey matching (e.g. Option+Space / Ctrl+Space)
        if not self._spec.is_modifier_only and keycode == self._spec.keycode:
            active_mods = flags & RelevantModifierMask
            if active_mods == self._spec.modifiers:
                if is_autorepeat:
                    return None
                return self._handle_trigger_down(ts)

        return None

    def on_key_up(self, keycode: int, _flags: int, now_sec: float | None = None) -> HotkeyAction | None:
        ts = time.monotonic() if now_sec is None else now_sec
        if not self._spec.is_modifier_only and keycode == self._spec.keycode:
            return self._handle_trigger_up(ts)
        return None

    def _handle_trigger_down(self, ts: float) -> HotkeyAction | None:
        if self._trigger_physically_down:
            return None
        self._trigger_physically_down = True

        if self._rejected_until_release:
            return None

        mode = self._config.trigger_mode
        if mode == "hold":
            if not self._active_recording:
                self._active_recording = True
                self._processing_cancellable = False
                self._press_timestamp_sec = ts
                return HotkeyAction.START
            return None

        if mode == "toggle":
            if not self._active_recording:
                self._active_recording = True
                self._processing_cancellable = False
                self._latched_handsfree = True
                self._press_timestamp_sec = ts
                return HotkeyAction.START
            self._active_recording = False
            self._latched_handsfree = False
            self._processing_cancellable = True
            return HotkeyAction.STOP

        # Hybrid mode
        if not self._active_recording:
            self._active_recording = True
            self._processing_cancellable = False
            self._latched_handsfree = False
            self._press_timestamp_sec = ts
            return HotkeyAction.START

        if self._latched_handsfree:
            self._active_recording = False
            self._latched_handsfree = False
            self._processing_cancellable = True
            return HotkeyAction.STOP

        return None

    def _handle_trigger_up(self, ts: float) -> HotkeyAction | None:
        if not self._trigger_physically_down:
            return None
        self._trigger_physically_down = False

        if self._rejected_until_release:
            self._rejected_until_release = False
            return None

        if not self._active_recording:
            return None

        mode = self._config.trigger_mode
        if mode == "hold":
            self._active_recording = False
            self._processing_cancellable = True
            return HotkeyAction.STOP

        if mode == "toggle":
            return None

        # Hybrid mode release
        if self._latched_handsfree:
            return None

        held_ms = (ts - self._press_timestamp_sec) * 1000.0
        if held_ms < float(self._config.hold_threshold_ms):
            self._latched_handsfree = True
            return None

        self._active_recording = False
        self._latched_handsfree = False
        self._processing_cancellable = True
        return HotkeyAction.STOP


class HotkeyMonitor:
    """macOS Quartz CGEventTap hardware listener with self-healing timeout recovery and NSEvent fallback."""

    def __init__(
        self,
        config: HotkeyConfig,
        on_action: Callable[[HotkeyAction], None],
    ) -> None:
        self._lock = threading.RLock()
        self._machine = HotkeyStateMachine(config)
        self._on_action = on_action
        self._tap: Any = None
        self._run_loop_source: Any = None
        self._tap_run_loop: Any = None
        self._tap_thread: threading.Thread | None = None
        self._ns_monitors: list[Any] = []
        self._backend: str = "stopped"
        self._tap_reenable_count: int = 0
        self._action_queue: queue.Queue[HotkeyAction | None] = queue.Queue()
        self._action_worker: threading.Thread | None = None

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def tap_reenable_count(self) -> int:
        return self._tap_reenable_count

    def update_config(self, config: HotkeyConfig) -> None:
        with self._lock:
            self._machine.update_config(config)

    def notify_start_rejected(self) -> None:
        with self._lock:
            self._machine.notify_start_rejected()

    def notify_processing_started(self) -> None:
        with self._lock:
            self._machine.notify_processing_started()

    def notify_session_idle(self) -> None:
        with self._lock:
            self._machine.notify_session_idle()

    def notify_external_stop(self) -> None:
        with self._lock:
            self._machine.notify_external_stop()

    def _ensure_action_worker(self) -> None:
        if self._action_worker is not None and self._action_worker.is_alive():
            return

        def _drain_actions() -> None:
            while True:
                act = self._action_queue.get()
                if act is None:
                    return
                self._emit_if_needed(act)

        worker = threading.Thread(target=_drain_actions, name="ai-ime-hotkey-dispatch", daemon=True)
        self._action_worker = worker
        worker.start()

    def start(self) -> str:
        if self._backend != "stopped":
            return self._backend
        self._ensure_action_worker()
        if self._start_quartz_event_tap():
            self._attach_escape_backup_monitors()
            self._backend = "quartz_event_tap"
            return self._backend
        if self._start_nsevent_fallback():
            self._backend = "nsevent_fallback"
            return self._backend
        self._backend = "unavailable"
        return self._backend

    def upgrade_to_event_tap_if_needed(self, *, force_restart: bool = False) -> str:
        """Recreate or promote hotkey monitor to active Quartz CGEventTap once Accessibility is granted."""
        if force_restart:
            self.stop()
            backend = self.start()
            logger.info("Hotkey monitor restarted after permission grant: backend=%s", backend)
            return backend
        if self._backend == "quartz_event_tap":
            return self._backend
        self._ensure_action_worker()
        if self._start_quartz_event_tap():
            if self._ns_monitors:
                try:
                    from AppKit import NSEvent

                    for mon in self._ns_monitors:
                        NSEvent.removeMonitor_(mon)
                except Exception:
                    pass
                self._ns_monitors.clear()
            self._attach_escape_backup_monitors()
            self._backend = "quartz_event_tap"
            logger.info("Hotkey monitor upgraded live to quartz_event_tap")
        elif self._backend in ("stopped", "unavailable") and self._start_nsevent_fallback():
            self._backend = "nsevent_fallback"
        return self._backend

    def stop(self) -> None:
        try:
            if self._tap is not None:
                import Quartz

                Quartz.CGEventTapEnable(self._tap, False)
                if self._tap_run_loop is not None:
                    Quartz.CFRunLoopStop(self._tap_run_loop)
        except Exception:
            pass
        self._tap = None
        self._run_loop_source = None
        self._tap_run_loop = None

        if self._ns_monitors:
            try:
                from AppKit import NSEvent

                for mon in self._ns_monitors:
                    NSEvent.removeMonitor_(mon)
            except Exception:
                pass
            self._ns_monitors.clear()

        with self._lock:
            self._machine.reset()
        self._backend = "stopped"
        if self._action_worker is not None and self._action_worker.is_alive():
            self._action_queue.put_nowait(None)
        self._action_worker = None

    def _emit_if_needed(self, action: HotkeyAction | None) -> None:
        if action is not None:
            try:
                self._on_action(action)
            except Exception:
                logger.exception("Hotkey action callback error for %s", action)

    def _handle_tap_disabled_event(self, event_type: int) -> bool:
        """Self-heal Quartz CGEventTap when macOS pauses it due to transient timeout (FEAT-01)."""
        import Quartz

        disabled_types = (
            Quartz.kCGEventTapDisabledByTimeout,
            Quartz.kCGEventTapDisabledByUserInput,
        )
        if event_type in disabled_types and self._tap is not None:
            Quartz.CGEventTapEnable(self._tap, True)
            self._tap_reenable_count += 1
            logger.warning("CGEventTap disabled (type=%s); auto-reenabled (#%d)", event_type, self._tap_reenable_count)
            return True
        return False

    def _start_quartz_event_tap(self) -> bool:
        try:
            import Quartz
        except Exception:
            return False

        ready_evt = threading.Event()
        created_ok = [False]

        def _tap_callback(_proxy: Any, event_type: int, event: Any, _refcon: Any) -> Any:
            if self._handle_tap_disabled_event(event_type):
                return event

            keycode = int(Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode))
            flags = int(Quartz.CGEventGetFlags(event))
            action: HotkeyAction | None = None
            swallow = False

            with self._lock:
                was_cancellable = self._machine.is_cancellable
                is_mod_only = self._machine._spec.is_modifier_only
                if event_type == Quartz.kCGEventFlagsChanged:
                    action = self._machine.on_flags_changed(keycode, flags)
                elif event_type == Quartz.kCGEventKeyDown:
                    is_repeat = bool(
                        Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventAutorepeat)
                    )
                    action = self._machine.on_key_down(keycode, flags, is_autorepeat=is_repeat)
                    if keycode == KVK_ESCAPE and was_cancellable and action == HotkeyAction.CANCEL:
                        swallow = True
                    elif not is_mod_only and action in (HotkeyAction.START, HotkeyAction.STOP):
                        swallow = True
                elif event_type == Quartz.kCGEventKeyUp:
                    action = self._machine.on_key_up(keycode, flags)
                    if not is_mod_only and action == HotkeyAction.STOP:
                        swallow = True

            if action is not None:
                # Dispatch off the CGEventTap thread immediately so opening CoreAudio mic never triggers tap timeout!
                self._action_queue.put_nowait(action)
            return None if swallow else event

        def _loop_worker() -> None:
            mask = (
                Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged)
                | Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown)
                | Quartz.CGEventMaskBit(Quartz.kCGEventKeyUp)
            )
            # Use kCGEventTapOptionDefault (authorized directly by Accessibility permission, unlike ListenOnly
            # which macOS Sequoia blocks with kCGEventTapDisabledByUserInput unless Input Monitoring is also set).
            tap = Quartz.CGEventTapCreate(
                Quartz.kCGSessionEventTap,
                Quartz.kCGHeadInsertEventTap,
                Quartz.kCGEventTapOptionDefault,
                mask,
                _tap_callback,
                None,
            )
            if tap is None:
                ready_evt.set()
                return

            self._tap = tap
            self._tap_callback_ref = _tap_callback
            source = Quartz.CFMachPortCreateRunLoopSource(None, tap, 0)
            self._run_loop_source = source
            rl = Quartz.CFRunLoopGetCurrent()
            self._tap_run_loop = rl
            Quartz.CFRunLoopAddSource(rl, source, Quartz.kCFRunLoopCommonModes)
            Quartz.CGEventTapEnable(tap, True)
            created_ok[0] = True
            ready_evt.set()
            Quartz.CFRunLoopRun()

        thread = threading.Thread(target=_loop_worker, name="ai-ime-quartz-tap", daemon=True)
        self._tap_thread = thread
        thread.start()
        ready_evt.wait(timeout=1.5)
        return created_ok[0]

    def _attach_escape_backup_monitors(self) -> None:
        """Attach lightweight AppKit Escape-only KeyDown monitors so `Esc` always cancels even if KeyDown bypasses EventTap."""
        if self._ns_monitors:
            return
        try:
            from AppKit import NSEvent, NSEventMaskKeyDown
        except Exception:
            return

        def _check_esc(ns_evt: Any) -> bool:
            try:
                if int(ns_evt.keyCode()) != KVK_ESCAPE:
                    return False
                action: HotkeyAction | None = None
                with self._lock:
                    if self._machine.is_cancellable:
                        action = self._machine.on_key_down(KVK_ESCAPE, 0, is_autorepeat=False)
                if action == HotkeyAction.CANCEL:
                    self._action_queue.put_nowait(action)
                    return True
            except Exception:
                pass
            return False

        g_mon = NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
            NSEventMaskKeyDown, lambda evt: _check_esc(evt)
        )
        if g_mon is not None:
            self._ns_monitors.append(g_mon)

        l_mon = NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
            NSEventMaskKeyDown, lambda evt: None if _check_esc(evt) else evt
        )
        if l_mon is not None:
            self._ns_monitors.append(l_mon)

    def _start_nsevent_fallback(self) -> bool:
        try:
            from AppKit import (
                NSEvent,
                NSEventMaskFlagsChanged,
                NSEventMaskKeyDown,
                NSEventMaskKeyUp,
            )
        except Exception:
            return False

        mask = NSEventMaskFlagsChanged | NSEventMaskKeyDown | NSEventMaskKeyUp

        def _handle(ns_evt: Any) -> None:
            try:
                etype = int(ns_evt.type())
                keycode = int(ns_evt.keyCode())
                flags = int(ns_evt.modifierFlags())
                action: HotkeyAction | None = None
                with self._lock:
                    if etype == 12:  # NSEventTypeFlagsChanged
                        action = self._machine.on_flags_changed(keycode, flags)
                    elif etype == 10:  # NSEventTypeKeyDown
                        action = self._machine.on_key_down(
                            keycode, flags, is_autorepeat=bool(ns_evt.isARepeat())
                        )
                    elif etype == 11:  # NSEventTypeKeyUp
                        action = self._machine.on_key_up(keycode, flags)
                self._emit_if_needed(action)
            except Exception:
                logger.debug("NSEvent fallback error", exc_info=True)

        global_mon = NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(mask, _handle)
        if global_mon is not None:
            self._ns_monitors.append(global_mon)

        def _local_handle(ns_evt: Any) -> Any:
            _handle(ns_evt)
            return ns_evt

        local_mon = NSEvent.addLocalMonitorForEventsMatchingMask_handler_(mask, _local_handle)
        if local_mon is not None:
            self._ns_monitors.append(local_mon)
        return bool(self._ns_monitors)
