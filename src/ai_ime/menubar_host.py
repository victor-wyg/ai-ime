"""L1 Pure Python Entrypoint, Native macOS Menu Bar Host (`NSStatusBar`) & Lightweight Signed `.app` Shell Builder.

Constitutional Layer: L1 (Top-Level Application Host — assembles L1 views, L2 controller, L3 local probe & L4 primitives).
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import json
import logging
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import sysconfig
import threading
from typing import Any, Callable

import objc

from ai_ime import APP_BUNDLE_ID, APP_DISPLAY_NAME, __version__
from ai_ime.atomic_injector import AtomicTextInjector
from ai_ime.floating_hud import FloatingHUD
from ai_ime.focus_inspector import check_accessibility_trusted, inspect_focused_target
from ai_ime.foundation import (
    FOCUS_LOCK_LABELS,
    HOTKEY_PRESET_LABELS,
    HUD_STYLE_LABELS,
    KVK_ESCAPE,
    TRIGGER_MODE_LABELS,
    ConfigStore,
    UpdateCheckResult,
    check_for_updates_from_feed,
)
from ai_ime.local_asr_pipeline import probe_local_environment
from ai_ime.session_controller import ControllerCallbacks, SessionController
from ai_ime.settings_window import (
    HUD_STYLE_ORDER,
    PRESET_ORDER,
    TRIGGER_ORDER,
    SettingsWindowController,
)

logger = logging.getLogger(__name__)

EXECUTABLE_NAME = "ai-ime-launcher"


def dispatch_to_cocoa_main(fn: Any, *args: Any) -> None:
    """Thread-safely dispatch UI mutations onto the Cocoa main RunLoop."""
    from PyObjCTools import AppHelper

    AppHelper.callAfter(fn, *args)


def play_system_sound_cue(cue_name: str) -> None:
    """Play a subtle non-blocking macOS system sound cue on main/UI layer."""
    sound_map = {
        "start": "Tink",
        "done": "Pop",
        "cancel": "Funk",
    }
    sys_name = sound_map.get(cue_name)
    if not sys_name:
        return
    try:
        from AppKit import NSSound

        snd = NSSound.soundNamed_(sys_name)
        if snd is not None:
            snd.play()
    except Exception:
        pass


def create_menubar_template_icon() -> Any:
    """Create crisp monochrome Apple `mic` template NSImage that adapts automatically to menu bar."""
    return create_menubar_state_icon("idle")


def create_menubar_state_icon(state: str = "idle") -> Any:
    """Create pure microphone menu bar icon:
    - `idle`: monochrome Apple template `mic` (`isTemplate() == True`)
    - `recording`: vibrant Coral-Red `mic.fill` (`isTemplate() == False`)
    - `asr` / `polish`: soft Indigo / Emerald `mic.fill` (`isTemplate() == False`)
    """
    from AppKit import (
        NSBezierPath,
        NSColor,
        NSImage,
        NSImageSymbolConfiguration,
        NSMakePoint,
        NSMakeRect,
        NSMakeSize,
    )

    is_idle = state == "idle"
    sym_name = "mic" if is_idle else "mic.fill"
    img = NSImage.imageWithSystemSymbolName_accessibilityDescription_(sym_name, APP_DISPLAY_NAME)
    if img is not None:
        size_cfg = NSImageSymbolConfiguration.configurationWithPointSize_weight_(15.0, 0.0)
        if is_idle:
            styled = img.imageWithSymbolConfiguration_(size_cfg) or img
            styled.setTemplate_(True)
            return styled

        if state == "recording":
            tint = NSColor.colorWithCalibratedRed_green_blue_alpha_(1.0, 0.24, 0.28, 1.0)
        elif state == "polish":
            tint = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.16, 0.78, 0.56, 1.0)
        else:
            tint = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.30, 0.58, 0.98, 1.0)

        if hasattr(NSImageSymbolConfiguration, "configurationWithPaletteColors_"):
            col_cfg = NSImageSymbolConfiguration.configurationWithPaletteColors_([tint])
            merged = size_cfg.configurationByApplyingConfiguration_(col_cfg)
            styled = img.imageWithSymbolConfiguration_(merged) or img
            styled.setTemplate_(False)
            return styled

    # Vector geometric outline/filled microphone fallback
    fallback = NSImage.alloc().initWithSize_(NSMakeSize(18.0, 18.0))
    fallback.lockFocus()
    if is_idle:
        draw_col = NSColor.blackColor()
    elif state == "recording":
        draw_col = NSColor.colorWithCalibratedRed_green_blue_alpha_(1.0, 0.24, 0.28, 1.0)
    else:
        draw_col = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.30, 0.58, 0.98, 1.0)
    draw_col.setStroke()
    draw_col.setFill()
    pill = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
        NSMakeRect(6.0, 6.5, 6.0, 9.0), 3.0, 3.0
    )
    pill.setLineWidth_(1.5)
    if is_idle:
        pill.stroke()
    else:
        pill.fill()
    stand = NSBezierPath.bezierPath()
    stand.setLineWidth_(1.5)
    stand.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_(
        NSMakePoint(9.0, 9.5), 5.2, 180.0, 360.0
    )
    stand.moveToPoint_(NSMakePoint(9.0, 4.3))
    stand.lineToPoint_(NSMakePoint(9.0, 2.0))
    stand.moveToPoint_(NSMakePoint(6.2, 2.0))
    stand.lineToPoint_(NSMakePoint(11.8, 2.0))
    stand.stroke()
    fallback.unlockFocus()
    fallback.setTemplate_(is_idle)
    return fallback


class _CarbonEventTypeSpec(ctypes.Structure):
    _fields_ = [("eventClass", ctypes.c_uint32), ("eventKind", ctypes.c_uint32)]


class _CarbonEventHotKeyID(ctypes.Structure):
    _fields_ = [("signature", ctypes.c_uint32), ("id", ctypes.c_uint32)]


_CARBON_EVENT_HANDLER_FN = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
)
_CARBON_CLASS_KEYBOARD = int.from_bytes(b"keyb", "big")
_CARBON_HOTKEY_PRESSED = 5
_CARBON_HOTKEY_SIG = int.from_bytes(b"AIME", "big")
_CARBON_CMD_KEY = 1 << 8
_CARBON_OPTION_KEY = 1 << 11
_CARBON_CTRL_KEY = 1 << 12


class CarbonEscapeHotKeyBridge:
    """System-level Carbon HIToolbox `RegisterEventHotKey` bridge for instant `Esc` cancellation.

    Registers `Esc` ONLY while a dictation session is active (recording or converting/polishing)
    and immediately unregisters on idle — requiring zero Input Monitoring keystroke permission
    and never intercepting `Esc` when AI-IME is idle.
    """

    def __init__(self, on_escape: Callable[[], None]) -> None:
        self._on_escape = on_escape
        self._carbon: Any = None
        self._target: Any = None
        self._handler_cb_ref: Any = None
        self._handler_ref = ctypes.c_void_p()
        self._hotkey_refs: list[ctypes.c_void_p] = []
        self._unavailable = False

    @property
    def is_armed(self) -> bool:
        return bool(self._hotkey_refs)

    def _ensure_installed(self) -> bool:
        if self._unavailable:
            return False
        if self._carbon is not None and self._target:
            return True
        try:
            lib = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Carbon.framework/Carbon")
            lib.GetApplicationEventTarget.restype = ctypes.c_void_p
            lib.InstallEventHandler.argtypes = [
                ctypes.c_void_p,
                _CARBON_EVENT_HANDLER_FN,
                ctypes.c_uint32,
                ctypes.POINTER(_CarbonEventTypeSpec),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.InstallEventHandler.restype = ctypes.c_int32
            lib.RegisterEventHotKey.argtypes = [
                ctypes.c_uint32,
                ctypes.c_uint32,
                _CarbonEventHotKeyID,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.RegisterEventHotKey.restype = ctypes.c_int32
            lib.UnregisterEventHotKey.argtypes = [ctypes.c_void_p]
            lib.UnregisterEventHotKey.restype = ctypes.c_int32

            target = lib.GetApplicationEventTarget()
            if not target:
                self._unavailable = True
                return False

            def _handle_hotkey(_next: Any, _evt: Any, _ud: Any) -> int:
                self.disarm()
                try:
                    self._on_escape()
                except Exception:
                    logger.debug("Carbon Escape callback error", exc_info=True)
                return 0

            cb = _CARBON_EVENT_HANDLER_FN(_handle_hotkey)
            spec = _CarbonEventTypeSpec(_CARBON_CLASS_KEYBOARD, _CARBON_HOTKEY_PRESSED)
            status = lib.InstallEventHandler(
                target, cb, 1, ctypes.byref(spec), None, ctypes.byref(self._handler_ref)
            )
            if status != 0:
                self._unavailable = True
                return False

            self._handler_cb_ref = cb
            self._target = target
            self._carbon = lib
            atexit.register(self.disarm)
            return True
        except Exception:
            self._unavailable = True
            return False

    def arm(self, active_preset: str = "right_option") -> bool:
        """Register `Esc` (plus modifier+Esc when holding a modifier hotkey) on main RunLoop."""
        if self._hotkey_refs:
            return True
        if not self._ensure_installed():
            return False

        mod_combos = [0]
        if active_preset == "right_cmd":
            mod_combos.append(_CARBON_CMD_KEY)
        elif active_preset in ("right_option", "option_space"):
            mod_combos.append(_CARBON_OPTION_KEY)
        elif active_preset == "ctrl_space":
            mod_combos.append(_CARBON_CTRL_KEY)

        for idx, mods in enumerate(mod_combos, start=1):
            hk_id = _CarbonEventHotKeyID(_CARBON_HOTKEY_SIG, idx)
            hk_ref = ctypes.c_void_p()
            st = self._carbon.RegisterEventHotKey(
                KVK_ESCAPE, mods, hk_id, self._target, 0, ctypes.byref(hk_ref)
            )
            if st == 0 and hk_ref.value:
                self._hotkey_refs.append(hk_ref)
        return bool(self._hotkey_refs)

    def disarm(self) -> None:
        """Immediately unregister `Esc` so normal applications receive `Esc` untouched when idle."""
        if not self._hotkey_refs or self._carbon is None:
            self._hotkey_refs.clear()
            return
        refs = list(self._hotkey_refs)
        self._hotkey_refs.clear()
        for ref in refs:
            try:
                if ref.value:
                    self._carbon.UnregisterEventHotKey(ref)
            except Exception:
                pass


def resolve_effective_update_feed_url(store: ConfigStore) -> str:
    """Resolve `latest.json` feed URL from env var, `config.json`, or `.app` `Info.plist` (`AIIMEUpdateFeedURL`)."""
    env_url = os.environ.get("AI_IME_UPDATE_FEED_URL", "").strip()
    if env_url:
        return env_url
    cfg_url = (store.config.update_feed_url or "").strip()
    if cfg_url:
        return cfg_url
    try:
        from Foundation import NSBundle

        info = NSBundle.mainBundle().infoDictionary()
        if info is not None:
            plist_url = str(info.get("AIIMEUpdateFeedURL") or "").strip()
            if plist_url:
                return plist_url
    except Exception:
        pass
    return ""


def _define_menubar_delegate_class() -> Any:
    from Foundation import NSObject

    try:
        return objc.lookUpClass("AIIMEMenuBarDelegate")
    except objc.nosuchclass_error:
        pass

    class AIIMEMenuBarDelegate(NSObject):  # type: ignore[misc,valid-type]
        def applicationDidFinishLaunching_(self, _notification: Any) -> None:
            owner = getattr(self, "_owner", None)
            if owner is not None:
                owner.on_app_launched()

        @objc.IBAction
        def onToggleDictation_(self, _sender: Any) -> None:
            self._owner.controller.toggle_from_ui()

        @objc.IBAction
        def onSelectHotkeyPreset_(self, sender: Any) -> None:
            preset = str(sender.representedObject() or "right_option")
            self._owner.store.update(lambda c: setattr(c.hotkey, "preset", preset))
            self._owner.controller.reload_hotkey_config()
            self._owner.refresh_menu_state()

        @objc.IBAction
        def onSelectTriggerMode_(self, sender: Any) -> None:
            mode = str(sender.representedObject() or "hybrid")
            self._owner.store.update(lambda c: setattr(c.hotkey, "trigger_mode", mode))
            self._owner.controller.reload_hotkey_config()
            self._owner.refresh_menu_state()

        @objc.IBAction
        def onToggleFocusLock_(self, _sender: Any) -> None:
            curr = self._owner.store.config.focus_lock_mode
            nxt = "follow_current" if curr == "lock_origin" else "lock_origin"
            self._owner.store.update(lambda c: setattr(c, "focus_lock_mode", nxt))
            self._owner.refresh_menu_state()

        @objc.IBAction
        def onSelectHUDStyle_(self, sender: Any) -> None:
            style = str(sender.representedObject() or "light")
            if style not in ("light", "dark"):
                style = "light"
            self._owner.store.update(lambda c: setattr(c, "hud_style", style))
            self._owner.hud.apply_theme()
            self._owner.refresh_menu_state()
            short_name = "白色风格" if style == "light" else "黑色风格"
            self._owner.hud.show_toast(f"已切换为{short_name}", "", 1.4, False)

        @objc.IBAction
        def onCopyHistoryEntry_(self, sender: Any) -> None:
            text = str(sender.representedObject() or "")
            if text:
                self._owner.injector.copy_text_persistently(text)
                self._owner.hud.show_toast("已复制到剪贴板", "", 1.4, False)

        @objc.IBAction
        def onResetHUDPosition_(self, _sender: Any) -> None:
            self._owner.hud.reset_to_default_position()
            self._owner.hud.show_toast("悬浮窗位置已重置", "", 1.4, False)

        @objc.IBAction
        def onOpenSettings_(self, _sender: Any) -> None:
            self._owner.settings_ui.show()

        @objc.IBAction
        def onCheckForUpdates_(self, _sender: Any) -> None:
            self._owner.check_for_updates_async(manual=True)

        @objc.IBAction
        def onCheckAccessibility_(self, _sender: Any) -> None:
            if check_accessibility_trusted(prompt=True):
                self._owner.controller.refresh_hotkey_backend(force_restart=True)
                self._owner.hud.show_toast("辅助功能权限已就绪", "", 1.5, False)
            else:
                self._owner.start_accessibility_grant_watcher()

        @objc.IBAction
        def onQuitApp_(self, _sender: Any) -> None:
            from AppKit import NSApplication

            self._owner.esc_bridge.disarm()
            self._owner.controller.shutdown()
            NSApplication.sharedApplication().terminate_(None)

    return AIIMEMenuBarDelegate


class MenuBarHostApp:
    """macOS Status Bar resident application wiring L1 views to L2 SessionController."""

    def __init__(self, store: ConfigStore, *, open_settings_on_launch: bool = False) -> None:
        self.store = store
        self.open_settings_on_launch = open_settings_on_launch
        self.injector = AtomicTextInjector()
        self._menu_items: dict[str, Any] = {}
        self._history_menu: Any = None
        self._status_item: Any = None
        self._delegate: Any = None
        self._ax_watch_timer: Any = None
        self._update_watch_timer: Any = None
        self.esc_bridge = CarbonEscapeHotKeyBridge(
            on_escape=lambda: self.controller.cancel_from_ui()
        )

        self.hud = FloatingHUD(
            store=store,
            on_finish_clicked=lambda: self.controller.toggle_from_ui(),
            on_cancel_clicked=lambda: self.controller.cancel_from_ui(),
        )
        self.settings_ui = SettingsWindowController(
            store=store,
            on_config_saved=self._on_settings_saved,
        )

        callbacks = ControllerCallbacks(
            on_recording_started=lambda app_name: dispatch_to_cocoa_main(
                self._handle_ui_recording_started, app_name
            ),
            on_processing_started=lambda: dispatch_to_cocoa_main(
                self._handle_ui_processing_stage, "asr"
            ),
            on_processing_stage=lambda stage: dispatch_to_cocoa_main(
                self._handle_ui_processing_stage, stage
            ),
            on_session_idle=lambda: dispatch_to_cocoa_main(self._handle_ui_session_idle),
            on_audio_level=lambda lvl: dispatch_to_cocoa_main(self.hud.update_audio_level, lvl),
            on_origin_lock_changed=lambda app_name, away: dispatch_to_cocoa_main(
                self.hud.update_origin_lock_badge, app_name, away
            ),
            on_toast=lambda badge, msg, warn: dispatch_to_cocoa_main(
                self.hud.show_toast, badge, msg, 2.6 if warn else 1.5, warn
            ),
            on_history_updated=lambda items: dispatch_to_cocoa_main(
                self._rebuild_history_submenu, items
            ),
            on_missing_model=lambda _reason: dispatch_to_cocoa_main(self.settings_ui.show),
            on_sound_cue=lambda cue: dispatch_to_cocoa_main(play_system_sound_cue, cue),
        )
        self.controller = SessionController(
            store=store,
            callbacks=callbacks,
            injector=self.injector,
        )

    def run(self) -> None:
        from AppKit import (
            NSApplication,
            NSApplicationActivationPolicyAccessory,
            NSStatusBar,
            NSVariableStatusItemLength,
        )
        from PyObjCTools import AppHelper

        app = NSApplication.sharedApplication()
        # Hide Dock icon cleanly even when started directly via pure Python CLI (`ai-ime`)!
        app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

        DelegateCls = _define_menubar_delegate_class()
        self._delegate = DelegateCls.alloc().init()
        self._delegate._owner = self
        app.setDelegate_(self._delegate)

        self._status_item = NSStatusBar.systemStatusBar().statusItemWithLength_(
            NSVariableStatusItemLength
        )
        btn = self._status_item.button()
        if btn is not None:
            btn.setImage_(create_menubar_template_icon())
            btn.setToolTip_(APP_DISPLAY_NAME)

        self._build_menu()
        self.refresh_menu_state()

        AppHelper.installMachInterrupt()
        AppHelper.runEventLoop()

    def set_menubar_icon_state(self, state: str) -> None:
        """Switch status bar microphone icon between monochrome template ('idle') and colored active states."""
        if self._status_item is None:
            return
        btn = self._status_item.button()
        if btn is not None:
            btn.setImage_(create_menubar_state_icon(state))

    def _handle_ui_recording_started(self, app_name: str) -> None:
        self.esc_bridge.arm(self.store.config.hotkey.preset)
        self.set_menubar_icon_state("recording")
        self.hud.show_recording(app_name)

    def _handle_ui_processing_stage(self, stage: str) -> None:
        self.esc_bridge.arm(self.store.config.hotkey.preset)
        self.set_menubar_icon_state(stage)
        self.hud.show_processing(stage)

    def _handle_ui_session_idle(self) -> None:
        self.esc_bridge.disarm()
        self.set_menubar_icon_state("idle")
        if getattr(self.hud, "_toast_timer", None) is None:
            self.hud.hide()

    def on_app_launched(self) -> None:
        backend = self.controller.start_background_monitors()
        cfg = self.store.config
        hk_label = cfg.hotkey.display_label()
        logger.info(
            "%s v%s ready | Pure On-Device | hotkey=%s (%s) | backend=%s",
            APP_DISPLAY_NAME,
            __version__,
            hk_label,
            cfg.hotkey.trigger_mode,
            backend,
        )
        ax_trusted = check_accessibility_trusted(prompt=False)
        if not ax_trusted:
            check_accessibility_trusted(prompt=True)
            self.start_accessibility_grant_watcher()
            self.hud.show_toast("请开启辅助功能权限", "", 2.6, True)
        else:
            self.hud.show_toast(f"已就绪 · 按 {hk_label}", "", 1.8, False)
        if self.open_settings_on_launch:
            self.settings_ui.show()
        if cfg.auto_check_updates and resolve_effective_update_feed_url(self.store):
            self.check_for_updates_async(manual=False, delay_sec=2.5)
            self._start_periodic_update_watcher()

    def _start_periodic_update_watcher(self) -> None:
        """Silently re-check `latest.json` once every 24 hours for long-running menu bar sessions (idle only)."""
        if self._update_watch_timer is not None:
            return
        try:
            from Foundation import NSTimer

            def _poll_updates(_timer: Any) -> None:
                if (
                    self.store.config.auto_check_updates
                    and not self.controller.is_active
                    and resolve_effective_update_feed_url(self.store)
                ):
                    self.check_for_updates_async(manual=False, delay_sec=0.0)

            self._update_watch_timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
                86400.0, True, _poll_updates
            )
        except Exception:
            logger.debug("Periodic update watcher setup skipped", exc_info=True)

    def check_for_updates_async(self, *, manual: bool = True, delay_sec: float = 0.0) -> None:
        """Check static `latest.json` release manifest asynchronously without blocking the Cocoa UI thread."""
        feed_url = resolve_effective_update_feed_url(self.store)
        if not feed_url:
            if manual:
                self.hud.show_toast(f"已是最新版本 v{__version__}", "", 1.8, False)
            return

        if manual:
            self.hud.show_toast("正在检查更新…", "", 1.2, False)

        def _worker() -> None:
            if delay_sec > 0.0:
                import time

                time.sleep(delay_sec)
            result = check_for_updates_from_feed(feed_url, __version__)
            dispatch_to_cocoa_main(self._present_update_check_result, result, manual)

        threading.Thread(target=_worker, name="ai-ime-update-check", daemon=True).start()

    def _show_info_alert(self, title: str, message: str) -> None:
        try:
            from AppKit import NSAlert, NSApp

            NSApp().activateIgnoringOtherApps_(True)
            alert = NSAlert.alloc().init()
            alert.setMessageText_(title)
            alert.setInformativeText_(message)
            alert.addButtonWithTitle_("好")
            alert.runModal()
        except Exception:
            logger.debug("Failed to present info NSAlert", exc_info=True)

    def _present_update_check_result(self, res: UpdateCheckResult, manual: bool) -> None:
        if res.error:
            logger.debug("Update check did not return a newer manifest: %s", res.error)
            if manual:
                if res.error == "not_found":
                    self.hud.show_toast(f"已是最新版本 v{__version__}", "", 1.8, False)
                else:
                    self._show_info_alert(
                        "暂时无法检查更新",
                        "无法连接更新服务，请检查网络连接后稍后再试。",
                    )
            return

        if not res.has_update:
            if manual:
                self.hud.show_toast(f"已是最新版本 v{__version__}", "", 1.8, False)
            return

        if not manual and (
            self.controller.is_active
            or res.latest_version == self.store.config.skipped_update_version
        ):
            return

        try:
            from AppKit import (
                NSAlert,
                NSAlertFirstButtonReturn,
                NSAlertThirdButtonReturn,
                NSApp,
                NSWorkspace,
            )
            from Foundation import NSURL

            NSApp().activateIgnoringOtherApps_(True)
            alert = NSAlert.alloc().init()
            alert.setMessageText_(f"发现新版本 v{res.latest_version}")
            notes_block = (res.notes or "包含界面与交互体验升级。").strip()
            alert.setInformativeText_(
                f"当前版本：v{res.current_version}\n\n"
                f"更新说明：\n{notes_block}\n\n"
                "下载新版安装包后直接拖入「应用程序」覆盖即可，现有配置与系统辅助功能/麦克风权限将自动保留。"
            )
            if res.download_url:
                alert.addButtonWithTitle_("前往下载更新")
                alert.addButtonWithTitle_("稍后提醒")
                alert.addButtonWithTitle_("跳过此版本")
            else:
                alert.addButtonWithTitle_("知道了")

            choice = int(alert.runModal())
            if res.download_url and choice == int(NSAlertFirstButtonReturn):
                ns_url = NSURL.URLWithString_(res.download_url)
                if ns_url is not None:
                    NSWorkspace.sharedWorkspace().openURL_(ns_url)
            elif res.download_url and choice == int(NSAlertThirdButtonReturn):
                self.store.update(
                    lambda c: setattr(c, "skipped_update_version", res.latest_version)
                )
        except Exception:
            logger.debug("Failed to present update alert", exc_info=True)

    def start_accessibility_grant_watcher(self) -> None:
        """Watch for first-run Accessibility grant in System Settings so hotkeys activate live without app restart."""
        if self._ax_watch_timer is not None:
            return
        try:
            from Foundation import NSTimer

            def _poll_ax(_timer: Any) -> None:
                if check_accessibility_trusted(prompt=False):
                    if self._ax_watch_timer is not None:
                        self._ax_watch_timer.invalidate()
                        self._ax_watch_timer = None
                    backend = self.controller.refresh_hotkey_backend(force_restart=True)
                    hk_label = self.store.config.hotkey.display_label()
                    logger.info("Accessibility granted live; hotkey backend=%s", backend)
                    self.hud.show_toast(f"已就绪 · 按 {hk_label}", "", 2.0, False)

            self._ax_watch_timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
                1.5, True, _poll_ax
            )
        except Exception:
            logger.debug("Accessibility watcher timer setup skipped", exc_info=True)

    def _on_settings_saved(self) -> None:
        self.controller.reload_hotkey_config()
        self.hud.apply_theme()
        self.refresh_menu_state()

    def _build_menu(self) -> None:
        from AppKit import NSMenu, NSMenuItem

        menu = NSMenu.alloc().init()

        def add_item(key: str, title: str, action: str | None, key_eq: str = "") -> Any:
            item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, key_eq)
            if action is not None:
                item.setTarget_(self._delegate)
            menu.addItem_(item)
            self._menu_items[key] = item
            return item

        hdr = add_item("hdr", f"{APP_DISPLAY_NAME} v{__version__}", None)
        hdr.setEnabled_(False)
        add_item("toggle", "开始 / 停止语音输入", "onToggleDictation:")

        hist_root = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "最近输入记录（点击复制）", None, ""
        )
        self._history_menu = NSMenu.alloc().init()
        empty_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("暂无记录", None, "")
        empty_item.setEnabled_(False)
        self._history_menu.addItem_(empty_item)
        hist_root.setSubmenu_(self._history_menu)
        menu.addItem_(hist_root)

        menu.addItem_(NSMenuItem.separatorItem())

        # Quick hotkey preset submenu
        hk_root = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("触发快捷键", None, "")
        hk_sub = NSMenu.alloc().init()
        for preset in PRESET_ORDER:
            mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                HOTKEY_PRESET_LABELS[preset], "onSelectHotkeyPreset:", ""
            )
            mi.setTarget_(self._delegate)
            mi.setRepresentedObject_(preset)
            hk_sub.addItem_(mi)
            self._menu_items[f"hk_{preset}"] = mi
        hk_root.setSubmenu_(hk_sub)
        menu.addItem_(hk_root)

        # Quick trigger mode submenu
        tm_root = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("按键模式", None, "")
        tm_sub = NSMenu.alloc().init()
        for tm in TRIGGER_ORDER:
            mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                TRIGGER_MODE_LABELS[tm], "onSelectTriggerMode:", ""
            )
            mi.setTarget_(self._delegate)
            mi.setRepresentedObject_(tm)
            tm_sub.addItem_(mi)
            self._menu_items[f"tm_{tm}"] = mi
        tm_root.setSubmenu_(tm_sub)
        menu.addItem_(tm_root)

        add_item("focus_lock", FOCUS_LOCK_LABELS["lock_origin"], "onToggleFocusLock:")

        # HUD Black / White style submenu
        hs_root = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("悬浮窗风格", None, "")
        hs_sub = NSMenu.alloc().init()
        for hs in HUD_STYLE_ORDER:
            mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                HUD_STYLE_LABELS[hs], "onSelectHUDStyle:", ""
            )
            mi.setTarget_(self._delegate)
            mi.setRepresentedObject_(hs)
            hs_sub.addItem_(mi)
            self._menu_items[f"hs_{hs}"] = mi
        hs_root.setSubmenu_(hs_sub)
        menu.addItem_(hs_root)

        add_item("reset_hud", "重置悬浮胶囊位置", "onResetHUDPosition:")

        menu.addItem_(NSMenuItem.separatorItem())
        add_item("settings", "偏好设置…", "onOpenSettings:", ",")
        add_item("check_update", "检查更新…", "onCheckForUpdates:")
        add_item("ax_check", "检查辅助功能权限…", "onCheckAccessibility:")
        menu.addItem_(NSMenuItem.separatorItem())
        add_item("quit", "退出", "onQuitApp:", "q")

        self._status_item.setMenu_(menu)

    def refresh_menu_state(self) -> None:
        cfg = self.store.config
        for preset in PRESET_ORDER:
            item = self._menu_items.get(f"hk_{preset}")
            if item is not None:
                item.setState_(1 if cfg.hotkey.preset == preset else 0)
        for tm in TRIGGER_ORDER:
            item = self._menu_items.get(f"tm_{tm}")
            if item is not None:
                item.setState_(1 if cfg.hotkey.trigger_mode == tm else 0)
        fl_item = self._menu_items.get("focus_lock")
        if fl_item is not None:
            fl_item.setState_(1 if cfg.focus_lock_mode == "lock_origin" else 0)
        for hs in HUD_STYLE_ORDER:
            hs_item = self._menu_items.get(f"hs_{hs}")
            if hs_item is not None:
                hs_item.setState_(1 if cfg.hud_style == hs else 0)

    def _rebuild_history_submenu(self, items: list[tuple[str, str]]) -> None:
        from AppKit import NSMenuItem

        if self._history_menu is None:
            return
        self._history_menu.removeAllItems()
        if not items:
            empty = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("暂无记录", None, "")
            empty.setEnabled_(False)
            self._history_menu.addItem_(empty)
            return
        for stamp, txt in items:
            short = txt.replace("\n", " ")
            if len(short) > 30:
                short = f"{short[:30]}…"
            mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                f"[{stamp}] {short}", "onCopyHistoryEntry:", ""
            )
            mi.setTarget_(self._delegate)
            mi.setRepresentedObject_(txt)
            self._history_menu.addItem_(mi)


# ---------------------------------------------------------------------------
# Lightweight Signed `.app` Launcher Shell Builder (Tens of KB, Zero Python Copy)
# ---------------------------------------------------------------------------


def generate_app_icon_icns(icns_path: Path) -> bool:
    """Render minimalist Apple-style AppIcon.icns (matte charcoal-black squircle + pure white outline mic)."""
    try:
        from AppKit import (
            NSBezierPath,
            NSBitmapImageRep,
            NSColor,
            NSGraphicsContext,
            NSMakePoint,
            NSMakeRect,
            NSPNGFileType,
        )

        chunks: list[bytes] = []
        for ostype, px_int in ((b"ic07", 128), (b"ic08", 256), (b"ic09", 512)):
            px = float(px_int)
            rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
                None, px_int, px_int, 8, 4, True, False, "NSCalibratedRGBColorSpace", 0, 0
            )
            ctx = NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)
            if ctx is None:
                return False
            NSGraphicsContext.saveGraphicsState()
            try:
                NSGraphicsContext.setCurrentContext_(ctx)

                pad = px * 0.095
                side = px - pad * 2.0
                radius = side * 0.225
                bg_rect = NSMakeRect(pad, pad, side, side)

                # Minimalist matte charcoal-black squircle with crisp white hairline border
                squircle = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(bg_rect, radius, radius)
                NSColor.colorWithCalibratedWhite_alpha_(0.09, 1.0).setFill()
                squircle.fill()

                NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.20).setStroke()
                squircle.setLineWidth_(px * 0.012)
                squircle.stroke()

                # Pure white geometric Apple-style centered outline microphone glyph
                NSColor.whiteColor().setStroke()
                lw = px * 0.044
                mic_w = px * 0.19
                mic_h = px * 0.31
                capsule = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                    NSMakeRect((px - mic_w) * 0.5, px * 0.43, mic_w, mic_h),
                    mic_w * 0.5,
                    mic_w * 0.5,
                )
                capsule.setLineWidth_(lw)
                capsule.stroke()

                stand = NSBezierPath.bezierPath()
                stand.setLineWidth_(lw)
                stand.setLineCapStyle_(1)
                stand.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_(
                    NSMakePoint(px * 0.5, px * 0.525), px * 0.195, 180.0, 360.0
                )
                stand.moveToPoint_(NSMakePoint(px * 0.5, px * 0.33))
                stand.lineToPoint_(NSMakePoint(px * 0.5, px * 0.24))
                stand.moveToPoint_(NSMakePoint(px * 0.39, px * 0.24))
                stand.lineToPoint_(NSMakePoint(px * 0.61, px * 0.24))
                stand.stroke()
            finally:
                NSGraphicsContext.restoreGraphicsState()

            png_data = rep.representationUsingType_properties_(NSPNGFileType, {})
            if png_data is None:
                return False
            png_bytes = bytes(png_data)
            chunks.append(ostype + struct.pack(">I", 8 + len(png_bytes)) + png_bytes)

        body = b"".join(chunks)
        icns_path.write_bytes(b"icns" + struct.pack(">I", 8 + len(body)) + body)
        return True
    except Exception:
        logger.debug("Optional ICNS icon generation skipped", exc_info=True)
        return False


def build_lightweight_app_shell(
    output_dir: Path,
    *,
    sign_identity: str = "-",
    python_executable: Path | None = None,
    update_feed_url: str = "",
) -> Path:
    """Compile a tens-of-KB native Mach-O `.app` shell loading user's Python runtime in-process & code-sign it.

    Supports official Apple Developer signing identities (e.g. `Developer ID Application: ...`
    or `Apple Development: ...`) via `sign_identity` or `CODESIGN_IDENTITY` env var, falling back to ad-hoc `-`.
    """
    # Preserve `.venv/bin/python` symlink path (do NOT `.resolve()` to underlying system framework)
    # so `Py_BytesMain` activates `pyvenv.cfg` and virtualenv `sys.prefix` natively.
    raw_py = python_executable or Path(sys.executable)
    py_exe = Path(os.path.abspath(os.path.expanduser(str(raw_py))))
    out_root = output_dir.expanduser().resolve()
    app_bundle = out_root / f"{APP_DISPLAY_NAME}.app"
    contents_dir = app_bundle / "Contents"
    macos_dir = contents_dir / "MacOS"
    resources_dir = contents_dir / "Resources"

    if app_bundle.exists():
        shutil.rmtree(app_bundle)
    macos_dir.mkdir(parents=True, exist_ok=True)
    resources_dir.mkdir(parents=True, exist_ok=True)

    icon_ok = generate_app_icon_icns(resources_dir / "AppIcon.icns")
    icon_plist_entry = (
        "    <key>CFBundleIconFile</key>\n    <string>AppIcon</string>\n" if icon_ok else ""
    )
    effective_feed = (update_feed_url or os.environ.get("UPDATE_FEED_URL", "")).strip()
    feed_plist_entry = (
        f"    <key>AIIMEUpdateFeedURL</key>\n    <string>{effective_feed}</string>\n"
        if effective_feed
        else ""
    )

    fw_prefix = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX") or ""
    ld_lib = sysconfig.get_config_var("LDLIBRARY") or ""
    py_dylib = str(Path(fw_prefix) / ld_lib) if (fw_prefix and ld_lib) else ""

    # Compute active Python site-packages paths (purelib + platlib) so thin shell resolves all wheels & C extensions
    sys_paths = sysconfig.get_paths()
    pkg_src_root = str(Path(__file__).resolve().parent.parent)
    py_path_entries: list[str] = [pkg_src_root]
    for key in ("purelib", "platlib"):
        candidate = sys_paths.get(key) or ""
        if candidate and candidate not in py_path_entries:
            py_path_entries.append(candidate)
    combined_pythonpath = ":".join(py_path_entries)

    info_plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>{APP_DISPLAY_NAME}</string>
    <key>CFBundleDisplayName</key>
    <string>{APP_DISPLAY_NAME}</string>
    <key>CFBundleIdentifier</key>
    <string>{APP_BUNDLE_ID}</string>
    <key>CFBundleVersion</key>
    <string>{__version__}</string>
    <key>CFBundleShortVersionString</key>
    <string>{__version__}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleExecutable</key>
    <string>{EXECUTABLE_NAME}</string>
{icon_plist_entry}{feed_plist_entry}    <key>CFBundleLocalizations</key>
    <array>
        <string>zh_CN</string>
        <string>en</string>
    </array>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>{APP_DISPLAY_NAME} 需要使用麦克风进行语音识别与智能输入（音频全程在内存中处理、不落盘）。</string>
</dict>
</plist>
"""
    (contents_dir / "Info.plist").write_text(info_plist, encoding="utf-8")

    c_source = out_root / "_thin_launcher.c"
    c_source.write_text(
        f"""#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

typedef int (*Py_BytesMain_t)(int, char **);

int main(int argc, char *argv[]) {{
    const char *python_bin = "{py_exe}";
    const char *python_dylib = "{py_dylib}";
    const char *py_path = "{combined_pythonpath}";

    setenv("PYTHONEXECUTABLE", python_bin, 1);
    setenv("PYTHONPATH", py_path, 1);

    int new_argc = argc + 2;
    char **new_argv = calloc((size_t)new_argc + 1, sizeof(char *));
    if (!new_argv) return 1;
    new_argv[0] = (char *)python_bin;
    new_argv[1] = "-m";
    new_argv[2] = "ai_ime.menubar_host";
    for (int i = 1; i < argc; i++) {{
        new_argv[i + 2] = argv[i];
    }}
    new_argv[new_argc] = NULL;

    if (python_dylib[0] != '\\0') {{
        void *handle = dlopen(python_dylib, RTLD_LAZY | RTLD_GLOBAL);
        if (handle) {{
            Py_BytesMain_t py_main = (Py_BytesMain_t)dlsym(handle, "Py_BytesMain");
            if (py_main) {{
                return py_main(new_argc, new_argv);
            }}
        }}
    }}

    execv(python_bin, new_argv);
    perror("execv failed");
    return 1;
}}
""",
        encoding="utf-8",
    )

    bin_target = macos_dir / EXECUTABLE_NAME
    try:
        subprocess.run(
            ["cc", "-O2", "-Wall", str(c_source), "-o", str(bin_target)],
            check=True,
        )
    finally:
        c_source.unlink(missing_ok=True)
    os.chmod(bin_target, 0o755)

    effective_identity = (
        sign_identity if sign_identity != "-" else os.environ.get("CODESIGN_IDENTITY", "-")
    ).strip() or "-"

    entitlements_path = out_root / "_entitlements.plist"
    sign_cmd = ["codesign", "--force", "--deep", "--sign", effective_identity]
    try:
        if effective_identity != "-":
            entitlements_path.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>com.apple.security.device.audio-input</key>
    <true/>
    <key>com.apple.security.cs.allow-jit</key>
    <true/>
    <key>com.apple.security.cs.allow-unsigned-executable-memory</key>
    <true/>
    <key>com.apple.security.cs.disable-library-validation</key>
    <true/>
</dict>
</plist>
""",
                encoding="utf-8",
            )
            sign_cmd.extend(
                ["--timestamp", "--options", "runtime", "--entitlements", str(entitlements_path)]
            )
        sign_cmd.append(str(app_bundle))
        subprocess.run(sign_cmd, check=True)
    finally:
        entitlements_path.unlink(missing_ok=True)
    return app_bundle


# ---------------------------------------------------------------------------
# CLI Entrypoints (`--doctor`, `--settings`, `--build-app`)
# ---------------------------------------------------------------------------


def run_doctor(store: ConfigStore) -> int:
    """Output structured JSON diagnostic report without opening UI windows."""
    cfg = store.config
    focus = inspect_focused_target()
    env_rep = probe_local_environment(cfg)

    payload = {
        "app_name": APP_DISPLAY_NAME,
        "bundle_id": APP_BUNDLE_ID,
        "version": __version__,
        "architecture_mode": "local_service_client_zero_embedded_weights",
        "config_path": str(store.path),
        "hotkey": cfg.hotkey.display_label(),
        "trigger_mode": cfg.hotkey.trigger_mode,
        "focus_lock_mode": cfg.focus_lock_mode,
        "hud_style": cfg.hud_style,
        "accessibility_trusted": focus.ax_trusted,
        "current_focus": {
            "app_name": focus.app_name,
            "bundle_id": focus.bundle_id,
            "role": focus.role,
            "is_editable": focus.is_editable,
            "reason": focus.reason,
        },
        "asr_service_url": cfg.local.asr_base_url,
        "asr_endpoint_valid": env_rep.asr_endpoint_valid,
        "asr_service_reachable": env_rep.asr_reachable,
        "asr_latency_ms": env_rep.asr_latency_ms,
        "asr_models": env_rep.discovered_asr_models,
        "llm_service_url": cfg.local.llm_base_url,
        "llm_endpoint_valid": env_rep.llm_endpoint_valid,
        "local_llm_reachable": env_rep.llm_reachable,
        "local_llm_latency_ms": env_rep.llm_latency_ms,
        "local_llm_models": env_rep.discovered_llm_models,
        "input_audio_devices": env_rep.input_audio_devices,
        "summary": env_rep.detail_message,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ai-ime",
        description="本地部署的 Apple Silicon macOS 原生 AI 语音输入法",
    )
    parser.add_argument("--settings", action="store_true", help="启动并立即打开原生偏好设置窗口")
    parser.add_argument("--doctor", action="store_true", help="执行运行环境、权限与模型服务连通性自检并输出 JSON")
    parser.add_argument("--check-updates", action="store_true", help="检查远程 latest.json 更新清单并输出 JSON")
    parser.add_argument("--build-app", action="store_true", help="生成仅数十 KB 的原生 Mach-O 轻量 .app 启动壳")
    parser.add_argument(
        "--output-dir",
        default="dist",
        help="配合 --build-app 指定 .app 输出目录（默认 dist）",
    )
    parser.add_argument(
        "--sign-identity",
        default="-",
        help="Apple Developer 签名证书名称（或通过环境变量 CODESIGN_IDENTITY 传入；默认本机自签 '-'）",
    )
    parser.add_argument(
        "--update-feed-url",
        default="",
        help="配合 --build-app 或 --check-updates 指定 latest.json 更新源地址",
    )
    parser.add_argument("--debug", action="store_true", help="启用调试日志")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if not args.debug:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)

    if args.build_app:
        bundle = build_lightweight_app_shell(
            Path(args.output_dir),
            sign_identity=args.sign_identity,
            update_feed_url=args.update_feed_url,
        )
        print(f"已生成轻量原生签名启动壳：{bundle}")
        return 0

    store = ConfigStore()
    if args.doctor:
        return run_doctor(store)
    if args.check_updates:
        feed = (args.update_feed_url or resolve_effective_update_feed_url(store)).strip()
        res = check_for_updates_from_feed(feed, __version__)
        print(
            json.dumps(
                {
                    "has_update": res.has_update,
                    "current_version": res.current_version,
                    "latest_version": res.latest_version,
                    "download_url": res.download_url,
                    "notes": res.notes,
                    "pub_date": res.pub_date,
                    "error": res.error,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    try:
        log_dir = store.path.parent
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "runtime.log"
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG if args.debug else logging.INFO)
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logging.getLogger().addHandler(fh)
        os.chmod(log_file, stat.S_IRUSR | stat.S_IWUSR)
    except Exception:
        pass

    host = MenuBarHostApp(store=store, open_settings_on_launch=args.settings)
    host.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
