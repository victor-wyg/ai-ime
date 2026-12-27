"""L1 Modern Vertical-Card Instant-Autosave Native macOS Preferences Window.

Constitutional Layer: L1 (Native AppKit Settings UI — imports ONLY `ai_ime.local_asr_pipeline` & `ai_ime.foundation`).
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

import objc

from ai_ime.foundation import (
    EndpointUrlError,
    FOCUS_LOCK_LABELS,
    HOTKEY_PRESET_LABELS,
    HUD_STYLE_LABELS,
    TRIGGER_MODE_LABELS,
    ConfigStore,
    format_model_display_name,
    normalize_http_endpoint_url,
)
from ai_ime.local_asr_pipeline import LocalEnvironmentReport, probe_local_environment

logger = logging.getLogger(__name__)

PRESET_ORDER = ["right_option", "right_cmd", "fn", "option_space", "ctrl_space"]
TRIGGER_ORDER = ["hybrid", "hold", "toggle"]
FOCUS_ORDER = ["lock_origin", "follow_current"]
HUD_STYLE_ORDER = ["light", "dark"]


def ensure_standard_edit_menu() -> None:
    """Install standard Cocoa Edit menu so Cmd+X/C/V/A/Z work inside all settings text fields & text views."""
    from AppKit import NSApp, NSMenu, NSMenuItem

    app = NSApp()
    if app is None:
        return
    main_menu = app.mainMenu()
    if main_menu is None:
        main_menu = NSMenu.alloc().init()
        app.setMainMenu_(main_menu)

    for idx in range(main_menu.numberOfItems()):
        item = main_menu.itemAtIndex_(idx)
        if item is not None and str(item.title()) == "Edit":
            return

    edit_root = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Edit", None, "")
    edit_menu = NSMenu.alloc().initWithTitle_("Edit")
    for title, selector, key in (
        ("Undo", "undo:", "z"),
        ("Redo", "redo:", "Z"),
        ("Cut", "cut:", "x"),
        ("Copy", "copy:", "c"),
        ("Paste", "paste:", "v"),
        ("Select All", "selectAll:", "a"),
    ):
        mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, selector, key)
        edit_menu.addItem_(mi)
    edit_root.setSubmenu_(edit_menu)
    main_menu.addItem_(edit_root)


def _define_settings_objc_classes() -> tuple[Any, Any, Any, Any]:
    from AppKit import NSBezierPath, NSColor, NSMakeRect, NSTextView, NSView
    from Foundation import NSObject

    try:
        target_cls = objc.lookUpClass("AIIMESettingsActionTarget")
        card_cls = objc.lookUpClass("AIIMESettingsCardView")
        frame_cls = objc.lookUpClass("AIIMERoundedInputFrameView")
        tv_cls = objc.lookUpClass("AIIMEMultiLineTextView")
        return target_cls, card_cls, frame_cls, tv_cls
    except objc.nosuchclass_error:
        pass

    class AIIMESettingsCardView(NSView):  # type: ignore[misc,valid-type]
        """Modern rounded macOS section card adapting cleanly to system Light & Dark appearances."""

        def isOpaque(self) -> bool:
            return False

        def drawRect_(self, _dirty_rect: Any) -> None:
            b = self.bounds()
            w = float(b.size.width)
            h = float(b.size.height)
            if w <= 4.0 or h <= 4.0:
                return
            rect = NSMakeRect(0.5, 0.5, w - 1.0, h - 1.0)
            path = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(rect, 11.0, 11.0)
            NSColor.controlBackgroundColor().setFill()
            path.fill()
            NSColor.separatorColor().setStroke()
            path.setLineWidth_(0.8)
            path.stroke()

    class AIIMERoundedInputFrameView(NSView):  # type: ignore[misc,valid-type]
        """Rounded `R=6pt` input container matching modern macOS Sequoia NSTextField corners."""

        def isOpaque(self) -> bool:
            return False

        def drawRect_(self, _dirty_rect: Any) -> None:
            b = self.bounds()
            w = float(b.size.width)
            h = float(b.size.height)
            if w <= 4.0 or h <= 4.0:
                return
            rect = NSMakeRect(0.5, 0.5, w - 1.0, h - 1.0)
            path = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(rect, 6.0, 6.0)
            NSColor.textBackgroundColor().setFill()
            path.fill()
            NSColor.separatorColor().setStroke()
            path.setLineWidth_(0.9)
            path.stroke()

    class AIIMEMultiLineTextView(NSTextView):  # type: ignore[misc,valid-type]
        """Multi-line scrollable text view exposing `stringValue`/`setStringValue_` parity with NSTextField."""

        def stringValue(self) -> str:
            return str(self.string() or "")

        def setStringValue_(self, val: str) -> None:
            self.setString_(str(val or ""))

    class AIIMESettingsActionTarget(NSObject):  # type: ignore[misc,valid-type]
        @objc.IBAction
        def onTabSwitched_(self, sender: Any) -> None:
            owner = getattr(self, "_owner", None)
            if owner is not None:
                owner.switch_page(int(sender.selectedSegment()))

        @objc.IBAction
        def onControlChanged_(self, _sender: Any) -> None:
            owner = getattr(self, "_owner", None)
            if owner is not None:
                owner.apply_changes_immediately(reprobe=False)

        @objc.IBAction
        def onProbeClicked_(self, _sender: Any) -> None:
            owner = getattr(self, "_owner", None)
            if owner is not None:
                owner.run_health_probe_async()

        def controlTextDidChange_(self, _notification: Any) -> None:
            owner = getattr(self, "_owner", None)
            if owner is not None:
                owner.apply_changes_immediately(reprobe=True)

        def controlTextDidEndEditing_(self, _notification: Any) -> None:
            owner = getattr(self, "_owner", None)
            if owner is not None:
                owner.apply_changes_immediately(reprobe=True)

        def textDidChange_(self, _notification: Any) -> None:
            owner = getattr(self, "_owner", None)
            if owner is not None:
                owner.apply_changes_immediately(reprobe=False)

        def windowWillClose_(self, _notification: Any) -> None:
            owner = getattr(self, "_owner", None)
            if owner is not None:
                owner.flush_on_close()

    return (
        AIIMESettingsActionTarget,
        AIIMESettingsCardView,
        AIIMERoundedInputFrameView,
        AIIMEMultiLineTextView,
    )


def _make_inline_badge_attr(text: str, color: Any) -> Any:
    from AppKit import (
        NSFont,
        NSFontAttributeName,
        NSForegroundColorAttributeName,
        NSMutableParagraphStyle,
        NSParagraphStyleAttributeName,
        NSTextAlignmentRight,
    )
    from Foundation import NSAttributedString

    para = NSMutableParagraphStyle.alloc().init()
    para.setAlignment_(NSTextAlignmentRight)
    attrs = {
        NSFontAttributeName: NSFont.systemFontOfSize_weight_(11.5, 0.25),
        NSForegroundColorAttributeName: color,
        NSParagraphStyleAttributeName: para,
    }
    return NSAttributedString.alloc().initWithString_attributes_(text, attrs)


class SettingsWindowController:
    """Modern vertical Top-Label / Bottom-Value card Preferences window with instant auto-save & live model lists."""

    def __init__(
        self,
        store: ConfigStore,
        *,
        on_config_saved: Callable[[], None] = lambda: None,
    ) -> None:
        self._store = store
        self._on_config_saved = on_config_saved
        self._window: Any = None
        self._target: Any = None
        self._controls: dict[str, Any] = {}
        self._pages: list[Any] = []
        self._is_populating: bool = False
        self._reprobe_timer: Any = None
        self._discovered_asr_models: list[str] = []
        self._discovered_llm_models: list[str] = []

    def show(self) -> None:
        from AppKit import NSApp

        ensure_standard_edit_menu()
        win = self._ensure_window()
        self._populate_controls()
        NSApp().activateIgnoringOtherApps_(True)
        win.makeKeyAndOrderFront_(None)
        self.run_health_probe_async()

    def switch_page(self, index: int) -> None:
        for idx, page in enumerate(self._pages):
            page.setHidden_(idx != index)
        if index == 1:
            self.run_health_probe_async()

    def _ensure_window(self) -> Any:
        if self._window is not None:
            return self._window

        from AppKit import (
            NSBackingStoreBuffered,
            NSBorderType,
            NSBox,
            NSBoxSeparator,
            NSButton,
            NSButtonTypeSwitch,
            NSColor,
            NSFocusRingTypeNone,
            NSFont,
            NSMakeRect,
            NSMakeSize,
            NSPopUpButton,
            NSScrollView,
            NSSegmentStyleRounded,
            NSSegmentedControl,
            NSTextAlignmentRight,
            NSTextField,
            NSView,
            NSWindow,
            NSWindowStyleMaskClosable,
            NSWindowStyleMaskTitled,
        )

        win_w, win_h = 468.0, 526.0
        win = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(280, 200, win_w, win_h),
            NSWindowStyleMaskTitled | NSWindowStyleMaskClosable,
            NSBackingStoreBuffered,
            False,
        )
        win.setTitle_("AI 语音输入法 — 偏好设置")
        win.setReleasedWhenClosed_(False)

        TargetCls, CardCls, InputFrameCls, MultiTextCls = _define_settings_objc_classes()
        target = TargetCls.alloc().init()
        target._owner = self
        self._target = target
        win.setDelegate_(target)

        root = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, win_w, win_h))

        # --- Modern Segmented Pill Header + Subtle Top-Right Auto-Save Status ---
        seg = NSSegmentedControl.segmentedControlWithLabels_trackingMode_target_action_(
            ["常规与交互", "本地服务"],
            0,  # NSSegmentSwitchTrackingSelectOne
            target,
            "onTabSwitched:",
        )
        seg.setSegmentStyle_(NSSegmentStyleRounded)
        seg.setWidth_forSegment_(108.0, 0)
        seg.setWidth_forSegment_(108.0, 1)
        seg.setSelectedSegment_(0)
        seg.setFrame_(NSMakeRect((win_w - 224.0) * 0.5, 482.0, 224.0, 28.0))
        root.addSubview_(seg)
        self._controls["tab_switcher"] = seg

        save_lbl = NSTextField.labelWithString_("")
        save_lbl.setFrame_(NSMakeRect(344.0, 487.0, 104.0, 18.0))
        save_lbl.setAlignment_(NSTextAlignmentRight)
        save_lbl.setFont_(NSFont.systemFontOfSize_(11.5))
        save_lbl.setTextColor_(NSColor.secondaryLabelColor())
        root.addSubview_(save_lbl)
        self._controls["probe_status"] = save_lbl

        def add_top_label(parent: Any, text: str, x: float, y: float, w: float = 388.0) -> Any:
            lbl = NSTextField.labelWithString_(text)
            lbl.setFrame_(NSMakeRect(x, y, w, 17.0))
            lbl.setFont_(NSFont.systemFontOfSize_weight_(12.0, 0.28))
            lbl.setTextColor_(NSColor.secondaryLabelColor())
            parent.addSubview_(lbl)
            return lbl

        def add_card_title(parent: Any, text: str, x: float, y: float) -> Any:
            lbl = NSTextField.labelWithString_(text)
            lbl.setFrame_(NSMakeRect(x, y, 150.0, 20.0))
            lbl.setFont_(NSFont.systemFontOfSize_weight_(13.0, 0.42))
            lbl.setTextColor_(NSColor.labelColor())
            parent.addSubview_(lbl)
            return lbl

        page_rect = NSMakeRect(22.0, 18.0, 424.0, 452.0)

        # =====================================================================
        # Page 1: 常规与交互 (Top-Label / Bottom-Control Vertical Card Layout)
        # =====================================================================
        p1 = NSView.alloc().initWithFrame_(page_rect)

        card_gen = CardCls.alloc().initWithFrame_(NSMakeRect(0.0, 122.0, 424.0, 326.0))
        add_card_title(card_gen, "输入与外观", 18.0, 290.0)

        add_top_label(card_gen, "触发快捷键", 18.0, 258.0)
        hk_pop = NSPopUpButton.alloc().initWithFrame_pullsDown_(NSMakeRect(16.0, 226.0, 392.0, 28.0), False)
        for key in PRESET_ORDER:
            hk_pop.addItemWithTitle_(HOTKEY_PRESET_LABELS[key])
        hk_pop.setTarget_(target)
        hk_pop.setAction_("onControlChanged:")
        card_gen.addSubview_(hk_pop)
        self._controls["hotkey_preset"] = hk_pop

        add_top_label(card_gen, "按键触发模式", 18.0, 190.0)
        tm_pop = NSPopUpButton.alloc().initWithFrame_pullsDown_(NSMakeRect(16.0, 158.0, 392.0, 28.0), False)
        for key in TRIGGER_ORDER:
            tm_pop.addItemWithTitle_(TRIGGER_MODE_LABELS[key])
        tm_pop.setTarget_(target)
        tm_pop.setAction_("onControlChanged:")
        card_gen.addSubview_(tm_pop)
        self._controls["trigger_mode"] = tm_pop

        add_top_label(card_gen, "跨窗口写回策略", 18.0, 122.0)
        fl_pop = NSPopUpButton.alloc().initWithFrame_pullsDown_(NSMakeRect(16.0, 90.0, 392.0, 28.0), False)
        for key in FOCUS_ORDER:
            fl_pop.addItemWithTitle_(FOCUS_LOCK_LABELS[key])
        fl_pop.setTarget_(target)
        fl_pop.setAction_("onControlChanged:")
        card_gen.addSubview_(fl_pop)
        self._controls["focus_lock_mode"] = fl_pop

        add_top_label(card_gen, "悬浮窗主题风格", 18.0, 54.0)
        hs_pop = NSPopUpButton.alloc().initWithFrame_pullsDown_(NSMakeRect(16.0, 22.0, 392.0, 28.0), False)
        for key in HUD_STYLE_ORDER:
            hs_pop.addItemWithTitle_(HUD_STYLE_LABELS[key])
        hs_pop.setTarget_(target)
        hs_pop.setAction_("onControlChanged:")
        card_gen.addSubview_(hs_pop)
        self._controls["hud_style"] = hs_pop

        p1.addSubview_(card_gen)

        card_sw = CardCls.alloc().initWithFrame_(NSMakeRect(0.0, 10.0, 424.0, 98.0))
        chk_focus = NSButton.alloc().initWithFrame_(NSMakeRect(18.0, 56.0, 388.0, 24.0))
        chk_focus.setButtonType_(NSButtonTypeSwitch)
        chk_focus.setTitle_("仅在光标聚焦可输入框时允许启动录音")
        chk_focus.setTarget_(target)
        chk_focus.setAction_("onControlChanged:")
        card_sw.addSubview_(chk_focus)
        self._controls["require_editable_focus"] = chk_focus

        div = NSBox.alloc().initWithFrame_(NSMakeRect(18.0, 48.0, 388.0, 1.0))
        div.setBoxType_(NSBoxSeparator)
        card_sw.addSubview_(div)

        chk_sound = NSButton.alloc().initWithFrame_(NSMakeRect(18.0, 15.0, 388.0, 24.0))
        chk_sound.setButtonType_(NSButtonTypeSwitch)
        chk_sound.setTitle_("播放轻量录音开始与上屏提示音")
        chk_sound.setTarget_(target)
        chk_sound.setAction_("onControlChanged:")
        card_sw.addSubview_(chk_sound)
        self._controls["play_sound_cues"] = chk_sound

        p1.addSubview_(card_sw)
        root.addSubview_(p1)

        # =====================================================================
        # Page 2: 本地服务 (Vertical Stacked Cards + Multi-line Hotwords + Inline Status)
        # =====================================================================
        p2 = NSView.alloc().initWithFrame_(page_rect)
        p2.setHidden_(True)

        # --- Card A: 语音识别服务 (ASR) ---
        card_asr = CardCls.alloc().initWithFrame_(NSMakeRect(0.0, 174.0, 424.0, 274.0))
        add_card_title(card_asr, "语音识别服务", 18.0, 238.0)

        asr_badge = NSButton.alloc().initWithFrame_(NSMakeRect(172.0, 238.0, 234.0, 20.0))
        asr_badge.setBordered_(False)
        asr_badge.setTarget_(target)
        asr_badge.setAction_("onProbeClicked:")
        asr_badge.setToolTip_("点击刷新连接状态与可用模型列表")
        asr_badge.setAttributedTitle_(_make_inline_badge_attr("检测中…", NSColor.secondaryLabelColor()))
        card_asr.addSubview_(asr_badge)
        self._controls["asr_status_badge"] = asr_badge

        add_top_label(card_asr, "服务地址", 18.0, 206.0, w=280.0)
        add_top_label(card_asr, "API Key", 308.0, 206.0, w=98.0)

        asr_url_field = NSTextField.alloc().initWithFrame_(NSMakeRect(18.0, 178.0, 280.0, 24.0))
        asr_url_field.setPlaceholderString_("http://127.0.0.1:8765/v1")
        asr_url_field.setDelegate_(target)
        card_asr.addSubview_(asr_url_field)
        self._controls["asr_base_url"] = asr_url_field

        asr_key_field = NSTextField.alloc().initWithFrame_(NSMakeRect(308.0, 178.0, 98.0, 24.0))
        asr_key_field.setPlaceholderString_("local")
        asr_key_field.setDelegate_(target)
        card_asr.addSubview_(asr_key_field)
        self._controls["asr_api_key"] = asr_key_field

        add_top_label(card_asr, "语音模型", 18.0, 146.0)
        asr_pop = NSPopUpButton.alloc().initWithFrame_pullsDown_(NSMakeRect(16.0, 114.0, 392.0, 28.0), False)
        asr_pop.setTarget_(target)
        asr_pop.setAction_("onControlChanged:")
        card_asr.addSubview_(asr_pop)
        self._controls["asr_model"] = asr_pop

        add_top_label(card_asr, "常用词汇（支持换行或逗号分隔人名、专有词）", 18.0, 86.0)
        hw_frame = InputFrameCls.alloc().initWithFrame_(NSMakeRect(18.0, 16.0, 388.0, 66.0))
        hw_scroll = NSScrollView.alloc().initWithFrame_(NSMakeRect(3.0, 3.0, 382.0, 60.0))
        hw_scroll.setHasVerticalScroller_(True)
        hw_scroll.setHasHorizontalScroller_(False)
        hw_scroll.setDrawsBackground_(False)
        hw_scroll.setBorderType_(0)  # NSNoBorder inside rounded R=6pt frame
        hw_scroll.setFocusRingType_(NSFocusRingTypeNone)

        content_sz = hw_scroll.contentSize()
        hw_tv = MultiTextCls.alloc().initWithFrame_(
            NSMakeRect(0.0, 0.0, float(content_sz.width), float(content_sz.height))
        )
        hw_tv.setMinSize_(NSMakeSize(0.0, float(content_sz.height)))
        hw_tv.setMaxSize_(NSMakeSize(1e7, 1e7))
        hw_tv.setVerticallyResizable_(True)
        hw_tv.setHorizontallyResizable_(False)
        hw_tv.setRichText_(False)
        hw_tv.setImportsGraphics_(False)
        hw_tv.setAutomaticQuoteSubstitutionEnabled_(False)
        hw_tv.setAutomaticDashSubstitutionEnabled_(False)
        hw_tv.setFont_(NSFont.systemFontOfSize_(12.5))
        hw_tv.setTextColor_(NSColor.textColor())
        hw_tv.setDrawsBackground_(False)
        hw_tv.setTextContainerInset_(NSMakeSize(4.0, 4.0))
        if hw_tv.textContainer() is not None:
            hw_tv.textContainer().setWidthTracksTextView_(True)
        hw_tv.setDelegate_(target)
        hw_scroll.setDocumentView_(hw_tv)
        hw_frame.addSubview_(hw_scroll)
        card_asr.addSubview_(hw_frame)
        self._controls["hotwords"] = hw_tv

        p2.addSubview_(card_asr)

        # --- Card B: 文本润色服务 (Configured = Active, Empty = Disabled) ---
        card_llm = CardCls.alloc().initWithFrame_(NSMakeRect(0.0, 6.0, 424.0, 154.0))
        add_card_title(card_llm, "文本润色服务", 18.0, 120.0)

        llm_badge = NSButton.alloc().initWithFrame_(NSMakeRect(160.0, 120.0, 246.0, 20.0))
        llm_badge.setBordered_(False)
        llm_badge.setTarget_(target)
        llm_badge.setAction_("onProbeClicked:")
        llm_badge.setToolTip_("点击刷新连接状态与可用润色模型列表")
        llm_badge.setAttributedTitle_(_make_inline_badge_attr("检测中…", NSColor.secondaryLabelColor()))
        card_llm.addSubview_(llm_badge)
        self._controls["llm_status_badge"] = llm_badge

        add_top_label(card_llm, "服务地址（留空则不启用润色，直接输出语音识别结果）", 18.0, 90.0)
        llm_url_field = NSTextField.alloc().initWithFrame_(NSMakeRect(18.0, 62.0, 388.0, 24.0))
        llm_url_field.setPlaceholderString_("例如 http://127.0.0.1:9931/v1（留空即停用）")
        llm_url_field.setDelegate_(target)
        card_llm.addSubview_(llm_url_field)
        self._controls["llm_base_url"] = llm_url_field

        add_top_label(card_llm, "润色模型", 18.0, 36.0)
        llm_pop = NSPopUpButton.alloc().initWithFrame_pullsDown_(NSMakeRect(16.0, 6.0, 392.0, 28.0), False)
        llm_pop.setTarget_(target)
        llm_pop.setAction_("onControlChanged:")
        card_llm.addSubview_(llm_pop)
        self._controls["llm_model"] = llm_pop

        p2.addSubview_(card_llm)
        root.addSubview_(p2)

        self._pages = [p1, p2]
        win.setContentView_(root)
        self._window = win
        return win

    def _rebuild_model_popup(
        self,
        popup_key: str,
        model_ids: list[str],
        selected_id: str,
        empty_placeholder: str,
    ) -> str:
        """Populate an NSPopUpButton strictly from live `/v1/models` IDs (showing clean display labels)."""
        from AppKit import NSMenu, NSMenuItem

        pop = self._controls[popup_key]
        menu = NSMenu.alloc().init()
        clean_ids = list(dict.fromkeys(m.strip() for m in model_ids if m.strip()))

        if not clean_ids:
            mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(empty_placeholder, None, "")
            mi.setRepresentedObject_("")
            menu.addItem_(mi)
            pop.setMenu_(menu)
            pop.setEnabled_(False)
            return ""

        pop.setEnabled_(True)
        chosen_idx = 0
        for idx, raw_id in enumerate(clean_ids):
            disp = format_model_display_name(raw_id) or raw_id
            mi = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(disp, None, "")
            mi.setRepresentedObject_(raw_id)
            mi.setToolTip_(raw_id)
            menu.addItem_(mi)
            if raw_id == selected_id or disp == selected_id:
                chosen_idx = idx

        pop.setMenu_(menu)
        pop.selectItemAtIndex_(chosen_idx)
        return clean_ids[chosen_idx]

    def _selected_popup_model_id(self, popup_key: str) -> str:
        pop = self._controls.get(popup_key)
        if pop is None or not bool(pop.isEnabled()):
            return ""
        item = pop.selectedItem()
        if item is None:
            return ""
        rep = item.representedObject()
        return str(rep if rep is not None else item.title() or "").strip()

    def _populate_controls(self) -> None:
        self._is_populating = True
        try:
            cfg = self._store.config
            hk_idx = PRESET_ORDER.index(cfg.hotkey.preset) if cfg.hotkey.preset in PRESET_ORDER else 0
            self._controls["hotkey_preset"].selectItemAtIndex_(hk_idx)

            tm_idx = TRIGGER_ORDER.index(cfg.hotkey.trigger_mode) if cfg.hotkey.trigger_mode in TRIGGER_ORDER else 0
            self._controls["trigger_mode"].selectItemAtIndex_(tm_idx)

            fl_idx = FOCUS_ORDER.index(cfg.focus_lock_mode) if cfg.focus_lock_mode in FOCUS_ORDER else 0
            self._controls["focus_lock_mode"].selectItemAtIndex_(fl_idx)

            hs_idx = HUD_STYLE_ORDER.index(cfg.hud_style) if cfg.hud_style in HUD_STYLE_ORDER else 0
            self._controls["hud_style"].selectItemAtIndex_(hs_idx)

            self._controls["require_editable_focus"].setState_(1 if cfg.require_editable_focus else 0)
            self._controls["play_sound_cues"].setState_(1 if cfg.play_sound_cues else 0)

            self._controls["asr_base_url"].setStringValue_(cfg.local.asr_base_url)
            self._controls["asr_api_key"].setStringValue_(cfg.local.asr_api_key)
            self._controls["hotwords"].setStringValue_(cfg.local.hotwords)

            shown_llm_url = cfg.local.llm_base_url if cfg.enable_semantic_polish else ""
            self._controls["llm_base_url"].setStringValue_(shown_llm_url)

            init_asr = self._discovered_asr_models or ([cfg.local.asr_model] if cfg.local.asr_model else [])
            self._rebuild_model_popup(
                "asr_model",
                init_asr,
                cfg.local.asr_model,
                "正在获取服务模型列表…",
            )

            if shown_llm_url.strip():
                init_llm = self._discovered_llm_models or ([cfg.local.llm_model] if cfg.local.llm_model else [])
                self._rebuild_model_popup(
                    "llm_model",
                    init_llm,
                    cfg.local.llm_model,
                    "正在获取服务模型列表…",
                )
            else:
                self._rebuild_model_popup("llm_model", [], "", "未配置润色服务")
        finally:
            self._is_populating = False

    def flush_on_close(self) -> None:
        if self._window is not None:
            try:
                self._window.makeFirstResponder_(None)
            except Exception:
                pass
        self.apply_changes_immediately(reprobe=False)

    def _schedule_debounced_reprobe(self) -> None:
        try:
            from Foundation import NSTimer

            if self._reprobe_timer is not None:
                self._reprobe_timer.invalidate()
                self._reprobe_timer = None

            def _fire(_t: Any) -> None:
                self._reprobe_timer = None
                self.run_health_probe_async()

            self._reprobe_timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
                0.45, False, _fire
            )
        except Exception:
            pass

    def apply_changes_immediately(self, *, reprobe: bool = False) -> bool:
        """Validate & immediately persist current UI controls to 0600 config.json (zero Save button needed)."""
        from AppKit import NSColor

        if self._is_populating:
            return True

        raw_asr_url = str(self._controls["asr_base_url"].stringValue() or "").strip()
        raw_llm_url = str(self._controls["llm_base_url"].stringValue() or "").strip()
        try:
            safe_asr_url = normalize_http_endpoint_url(raw_asr_url)
            safe_llm_url = normalize_http_endpoint_url(raw_llm_url) if raw_llm_url else ""
        except EndpointUrlError:
            self._controls["probe_status"].setTextColor_(NSColor.systemRedColor())
            self._controls["probe_status"].setStringValue_("❌ 地址格式有误")
            return False

        hk_idx = int(self._controls["hotkey_preset"].indexOfSelectedItem())
        tm_idx = int(self._controls["trigger_mode"].indexOfSelectedItem())
        fl_idx = int(self._controls["focus_lock_mode"].indexOfSelectedItem())
        hs_idx = int(self._controls["hud_style"].indexOfSelectedItem())
        asr_key_val = str(self._controls["asr_api_key"].stringValue() or "").strip()
        hotwords_val = str(self._controls["hotwords"].stringValue() or "").strip()

        selected_asr_model = self._selected_popup_model_id("asr_model") or self._store.config.local.asr_model
        selected_llm_model = self._selected_popup_model_id("llm_model") or self._store.config.local.llm_model
        polish_active = bool(safe_llm_url)

        if not polish_active:
            self._is_populating = True
            try:
                self._rebuild_model_popup("llm_model", [], "", "未配置润色服务")
                self._controls["llm_status_badge"].setAttributedTitle_(
                    _make_inline_badge_attr("○ 未配置（直出识别结果）", NSColor.secondaryLabelColor())
                )
            finally:
                self._is_populating = False

        def _apply(c: Any) -> None:
            c.hotkey.preset = PRESET_ORDER[max(0, hk_idx)]
            c.hotkey.trigger_mode = TRIGGER_ORDER[max(0, tm_idx)]
            c.focus_lock_mode = FOCUS_ORDER[max(0, fl_idx)]
            c.hud_style = HUD_STYLE_ORDER[max(0, hs_idx)]
            c.require_editable_focus = bool(self._controls["require_editable_focus"].state())
            c.play_sound_cues = bool(self._controls["play_sound_cues"].state())
            c.local.asr_base_url = safe_asr_url
            c.local.asr_api_key = asr_key_val
            c.local.asr_model = selected_asr_model
            c.local.hotwords = hotwords_val
            c.enable_semantic_polish = polish_active
            c.local.llm_base_url = safe_llm_url
            c.local.llm_model = selected_llm_model if polish_active else ""

        self._store.update(_apply)
        self._controls["probe_status"].setTextColor_(NSColor.secondaryLabelColor())
        self._controls["probe_status"].setStringValue_("✓ 已自动保存")
        self._on_config_saved()

        if reprobe:
            self._schedule_debounced_reprobe()
        return True

    save_from_controls = apply_changes_immediately

    def _apply_live_probe_report(self, report: LocalEnvironmentReport, polish_configured: bool) -> None:
        from AppKit import NSColor

        green = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.08, 0.62, 0.38, 1.0)
        amber = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.78, 0.44, 0.06, 1.0)
        red = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.84, 0.22, 0.26, 1.0)
        muted = NSColor.secondaryLabelColor()

        # 1. Update ASR inline badge & live `/v1/models` dropdown
        if report.asr_reachable:
            ms_txt = f" · {report.asr_latency_ms} ms" if report.asr_latency_ms is not None else ""
            self._controls["asr_status_badge"].setAttributedTitle_(
                _make_inline_badge_attr(f"● 已连接{ms_txt}  ↻", green)
            )
        elif "API Key" in report.detail_message:
            self._controls["asr_status_badge"].setAttributedTitle_(
                _make_inline_badge_attr("● API Key 不匹配  ↻", red)
            )
        else:
            self._controls["asr_status_badge"].setAttributedTitle_(
                _make_inline_badge_attr("● 未连接  ↻", amber)
            )

        self._discovered_asr_models = list(report.discovered_asr_models)
        self._is_populating = True
        try:
            picked_asr = self._rebuild_model_popup(
                "asr_model",
                self._discovered_asr_models,
                self._store.config.local.asr_model,
                "未获取到模型（请检查服务连接）",
            )
        finally:
            self._is_populating = False

        # 2. Update LLM inline badge & live `/v1/models` dropdown
        if not polish_configured:
            self._discovered_llm_models = []
            self._controls["llm_status_badge"].setAttributedTitle_(
                _make_inline_badge_attr("○ 未配置（直出识别结果）", muted)
            )
            self._is_populating = True
            try:
                picked_llm = self._rebuild_model_popup("llm_model", [], "", "未配置润色服务")
            finally:
                self._is_populating = False
        else:
            if report.llm_reachable:
                ms_txt = f" · {report.llm_latency_ms} ms" if report.llm_latency_ms is not None else ""
                self._controls["llm_status_badge"].setAttributedTitle_(
                    _make_inline_badge_attr(f"● 已连接{ms_txt}  ↻", green)
                )
            else:
                self._controls["llm_status_badge"].setAttributedTitle_(
                    _make_inline_badge_attr("● 未连接（自动直出原稿） ↻", amber)
                )
            self._discovered_llm_models = list(report.discovered_llm_models)
            self._is_populating = True
            try:
                picked_llm = self._rebuild_model_popup(
                    "llm_model",
                    self._discovered_llm_models,
                    self._store.config.local.llm_model,
                    "未获取到模型（请检查服务连接）",
                )
            finally:
                self._is_populating = False

        # Sync auto-discovered active model ID into config if outdated/empty
        cfg_now = self._store.config
        need_sync = False
        if picked_asr and picked_asr != cfg_now.local.asr_model:
            need_sync = True
        if polish_configured and picked_llm and picked_llm != cfg_now.local.llm_model:
            need_sync = True
        if need_sync:
            self._store.update(
                lambda c: (
                    setattr(c.local, "asr_model", picked_asr or c.local.asr_model),
                    setattr(
                        c.local,
                        "llm_model",
                        (picked_llm or c.local.llm_model) if polish_configured else "",
                    ),
                )
            )

    def run_health_probe_async(self) -> None:
        from AppKit import NSColor
        from PyObjCTools import AppHelper

        raw_asr_url = str(self._controls["asr_base_url"].stringValue() or "").strip()
        raw_asr_key = str(self._controls["asr_api_key"].stringValue() or "").strip()
        raw_llm_url = str(self._controls["llm_base_url"].stringValue() or "").strip()
        polish_configured = bool(raw_llm_url)

        self._controls["asr_status_badge"].setAttributedTitle_(
            _make_inline_badge_attr("检测中…", NSColor.secondaryLabelColor())
        )
        if polish_configured:
            self._controls["llm_status_badge"].setAttributedTitle_(
                _make_inline_badge_attr("检测中…", NSColor.secondaryLabelColor())
            )
        else:
            self._controls["llm_status_badge"].setAttributedTitle_(
                _make_inline_badge_attr("○ 未配置（直出识别结果）", NSColor.secondaryLabelColor())
            )

        def _worker() -> None:
            snap = self._store.config.to_dict()
            snap["local"]["asr_base_url"] = raw_asr_url
            snap["local"]["asr_api_key"] = raw_asr_key
            snap["local"]["llm_base_url"] = raw_llm_url
            snap["enable_semantic_polish"] = polish_configured
            temp_cfg = self._store.config.from_dict(snap)
            report = probe_local_environment(temp_cfg)
            AppHelper.callAfter(self._apply_live_probe_report, report, polish_configured)

        threading.Thread(target=_worker, name="ai-ime-settings-probe", daemon=True).start()
