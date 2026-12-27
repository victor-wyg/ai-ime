"""L1 Non-Activating Scheme-D Floating HUD Capsule (White Ceramic & Dark Space Themes, Multi-Display Safe & Zero Focus Stealing).

Constitutional Layer: L1 (Native AppKit UI View — imports ONLY `ai_ime.foundation`).
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable

import objc

from ai_ime.foundation import ConfigStore

logger = logging.getLogger(__name__)

HUD_WIDTH = 348.0
HUD_HEIGHT = 46.0
SCREEN_MARGIN = 24.0


def clamp_hud_origin_to_visible_frames(
    x: float | None,
    y: float | None,
    visible_frames: list[tuple[float, float, float, float]],
    *,
    hud_w: float = HUD_WIDTH,
    hud_h: float = HUD_HEIGHT,
) -> tuple[float, float]:
    """Clamp or reset HUD coordinates safely across multiple monitors (auto-recovers when external display unplugs).

    Each frame in `visible_frames` is `(origin_x, origin_y, width, height)`; index 0 is primary screen.
    """
    if not visible_frames:
        return (420.0, 96.0)

    px, py, pw, ph = visible_frames[0]
    default_x = px + (pw - hud_w) * 0.5
    default_y = py + 68.0

    if x is None or y is None:
        return (round(default_x, 1), round(default_y, 1))

    center_x = x + hud_w * 0.5
    center_y = y + hud_h * 0.5

    for fx, fy, fw, fh in visible_frames:
        if (fx <= center_x <= fx + fw) and (fy <= center_y <= fy + fh):
            clamped_x = max(fx + 8.0, min(x, fx + fw - hud_w - 8.0))
            clamped_y = max(fy + 8.0, min(y, fy + fh - hud_h - 8.0))
            return (round(clamped_x, 1), round(clamped_y, 1))

    # Saved coordinate lies on a disconnected monitor -> safely return to primary screen visible area (FEAT-08)
    return (round(default_x, 1), round(default_y, 1))


def _query_macos_visible_frames() -> list[tuple[float, float, float, float]]:
    try:
        from AppKit import NSScreen

        frames: list[tuple[float, float, float, float]] = []
        for scr in NSScreen.screens() or []:
            vf = scr.visibleFrame()
            frames.append(
                (
                    float(vf.origin.x),
                    float(vf.origin.y),
                    float(vf.size.width),
                    float(vf.size.height),
                )
            )
        return frames
    except Exception:
        return []


def _make_centered_attr_title(text: str, color: Any, font_size: float = 11.5, weight: float = 0.25) -> Any:
    """Create a centered NSAttributedString for custom borderless pill/circle NSButtons."""
    from AppKit import (
        NSFont,
        NSFontAttributeName,
        NSForegroundColorAttributeName,
        NSMutableParagraphStyle,
        NSParagraphStyleAttributeName,
        NSTextAlignmentCenter,
    )
    from Foundation import NSAttributedString

    para = NSMutableParagraphStyle.alloc().init()
    para.setAlignment_(NSTextAlignmentCenter)
    attrs = {
        NSFontAttributeName: NSFont.systemFontOfSize_weight_(font_size, weight),
        NSForegroundColorAttributeName: color,
        NSParagraphStyleAttributeName: para,
    }
    return NSAttributedString.alloc().initWithString_attributes_(text, attrs)


def _define_non_activating_panel_classes() -> tuple[Any, Any, Any, Any, Any]:
    """Define custom ObjC NSPanel & pure-vector Scheme-D views/buttons once per process (zero CALayer CGColor warnings)."""
    from AppKit import NSBezierPath, NSButton, NSColor, NSMakeRect, NSPanel, NSView
    from Foundation import NSObject

    try:
        panel_cls = objc.lookUpClass("AIIMENonActivatingPanel")
        surf_cls = objc.lookUpClass("AIIMESchemeDCapsuleView")
        pill_cls = objc.lookUpClass("AIIMEVectorShapeView")
        btn_cls = objc.lookUpClass("AIIMEVectorPillButton")
        target_cls = objc.lookUpClass("AIIMEHUDButtonTarget")
        return panel_cls, surf_cls, pill_cls, btn_cls, target_cls
    except objc.nosuchclass_error:
        pass

    class AIIMENonActivatingPanel(NSPanel):  # type: ignore[misc,valid-type]
        def canBecomeKeyWindow(self) -> bool:
            return False

        def canBecomeMainWindow(self) -> bool:
            return False

    class AIIMEVectorShapeView(NSView):  # type: ignore[misc,valid-type]
        """Pure-vector rounded dot or waveform bar view with true transparent corners."""

        def isOpaque(self) -> bool:
            return False

        def hitTest_(self, _pt: Any) -> Any:
            return None

        def drawRect_(self, _dirty_rect: Any) -> None:
            fill = getattr(self, "_fill_color", None)
            if fill is None:
                return
            b = self.bounds()
            w = float(b.size.width)
            h = float(b.size.height)
            if w <= 0.5 or h <= 0.5:
                return
            r = min(w, h) * 0.5
            fill.setFill()
            NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                NSMakeRect(0.0, 0.0, w, h), r, r
            ).fill()

    class AIIMEVectorPillButton(NSButton):  # type: ignore[misc,valid-type]
        """Pure-vector rounded pill / circle NSButton that never steals focus and has zero rectangular bezel."""

        def isOpaque(self) -> bool:
            return False

        def drawRect_(self, dirty_rect: Any) -> None:
            bg = getattr(self, "_bg_color", None)
            b = self.bounds()
            w = float(b.size.width)
            h = float(b.size.height)
            if bg is not None and w > 1.0 and h > 1.0:
                r = h * 0.5
                bg.setFill()
                NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                    NSMakeRect(0.0, 0.0, w, h), r, r
                ).fill()
            objc.super(AIIMEVectorPillButton, self).drawRect_(dirty_rect)

    class AIIMESchemeDCapsuleView(NSView):  # type: ignore[misc,valid-type]
        """Vector-drawn Scheme-D rounded capsule surface: 100% zero rectangular corners in both Light & Dark styles."""

        def isOpaque(self) -> bool:
            return False

        def acceptsFirstMouse_(self, _event: Any) -> bool:
            return True

        def drawRect_(self, _dirty_rect: Any) -> None:
            bounds = self.bounds()
            w = float(bounds.size.width)
            h = float(bounds.size.height)
            if w <= 4.0 or h <= 4.0:
                return

            is_dark = getattr(self, "_is_dark_theme", False)
            inset = 0.8
            pill_rect = NSMakeRect(inset, inset, w - inset * 2.0, h - inset * 2.0)
            radius = (h - inset * 2.0) * 0.5
            path = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(pill_rect, radius, radius)

            if is_dark:
                fill_color = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.105, 0.114, 0.142, 0.95)
                border_color = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.145, 0.156, 0.192, 0.95)
            else:
                fill_color = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.988, 0.988, 0.996, 0.97)
                border_color = fill_color

            fill_color.setFill()
            path.fill()

            border_color.setStroke()
            path.setLineWidth_(0.6)
            path.stroke()

        def mouseDown_(self, _event: Any) -> None:
            win = self.window()
            if win is None:
                return
            from AppKit import NSEvent

            self._drag_start_mouse = NSEvent.mouseLocation()
            self._drag_start_origin = win.frame().origin

        def mouseDragged_(self, _event: Any) -> None:
            win = self.window()
            if win is None or not hasattr(self, "_drag_start_mouse"):
                return
            from AppKit import NSEvent, NSMakePoint

            now_pt = NSEvent.mouseLocation()
            dx = float(now_pt.x) - float(self._drag_start_mouse.x)
            dy = float(now_pt.y) - float(self._drag_start_mouse.y)
            new_x = float(self._drag_start_origin.x) + dx
            new_y = float(self._drag_start_origin.y) + dy
            clamped_x, clamped_y = clamp_hud_origin_to_visible_frames(
                new_x, new_y, _query_macos_visible_frames()
            )
            win.setFrameOrigin_(NSMakePoint(clamped_x, clamped_y))

        def mouseUp_(self, _event: Any) -> None:
            win = self.window()
            owner = getattr(self, "_hud_owner", None)
            if win is not None and owner is not None:
                origin = win.frame().origin
                owner.persist_dragged_origin(float(origin.x), float(origin.y))

    class AIIMEHUDButtonTarget(NSObject):  # type: ignore[misc,valid-type]
        @objc.IBAction
        def onFinishClicked_(self, _sender: Any) -> None:
            owner = getattr(self, "_hud_owner", None)
            if owner is not None:
                owner.trigger_finish()

        @objc.IBAction
        def onCancelClicked_(self, _sender: Any) -> None:
            owner = getattr(self, "_hud_owner", None)
            if owner is not None:
                owner.trigger_cancel()

    return (
        AIIMENonActivatingPanel,
        AIIMESchemeDCapsuleView,
        AIIMEVectorShapeView,
        AIIMEVectorPillButton,
        AIIMEHUDButtonTarget,
    )


class FloatingHUD:
    """Native macOS Scheme-D non-activating dictation capsule (White Ceramic / Dark Space dual styles)."""

    def __init__(
        self,
        store: ConfigStore,
        *,
        on_finish_clicked: Callable[[], None] = lambda: None,
        on_cancel_clicked: Callable[[], None] = lambda: None,
    ) -> None:
        self._store = store
        self._on_finish_clicked = on_finish_clicked
        self._on_cancel_clicked = on_cancel_clicked

        self._panel: Any = None
        self._surface_view: Any = None
        self._rec_dot: Any = None
        self._status_label: Any = None
        self._timer_label: Any = None
        self._bars: list[Any] = []
        self._finish_btn: Any = None
        self._cancel_btn: Any = None
        self._btn_target: Any = None

        self._clock_timer: Any = None
        self._proc_timer: Any = None
        self._toast_timer: Any = None
        self._record_start_ts: float = 0.0
        self._origin_app_name: str = ""
        self._is_recording_mode: bool = False
        self._processing_stage: str = ""  # '' | 'asr' | 'polish'
        self._is_locked_away: bool = False
        self._is_warn_toast: bool = False
        self._pulse_high: bool = True
        self._wave_history: list[float] = [0.10, 0.16, 0.24, 0.22, 0.15, 0.10]

    def _is_dark(self) -> bool:
        return self._store.config.hud_style == "dark"

    def _palette(self) -> dict[str, Any]:
        from AppKit import NSColor

        if self._is_dark():
            return {
                "dot_rec": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.98, 0.36, 0.48, 1.0),
                "dot_rec_dim": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.98, 0.36, 0.48, 0.38),
                "dot_proc": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.45, 0.68, 1.0, 0.98),
                "dot_polish": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.32, 0.88, 0.68, 0.98),
                "bar": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.94, 0.96, 0.98, 0.95),
                "bar_proc": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.45, 0.68, 1.0, 0.92),
                "bar_polish": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.32, 0.88, 0.68, 0.92),
                "timer": NSColor.colorWithCalibratedWhite_alpha_(0.98, 1.0),
                "label": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.80, 0.84, 0.90, 1.0),
                "label_lock": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.98, 0.76, 0.22, 1.0),
                "toast_ok": NSColor.colorWithCalibratedWhite_alpha_(0.98, 1.0),
                "toast_warn": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.99, 0.82, 0.30, 1.0),
                "finish_bg": NSColor.colorWithCalibratedWhite_alpha_(0.97, 1.0),
                "finish_fg": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.06, 0.09, 0.16, 1.0),
                "cancel_bg": NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.13),
                "cancel_fg": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.82, 0.85, 0.90, 1.0),
            }
        return {
            "dot_rec": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.95, 0.24, 0.37, 1.0),
            "dot_rec_dim": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.95, 0.24, 0.37, 0.38),
            "dot_proc": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.24, 0.48, 0.96, 0.96),
            "dot_polish": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.10, 0.68, 0.48, 0.96),
            "bar": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.12, 0.16, 0.23, 0.92),
            "bar_proc": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.24, 0.48, 0.96, 0.90),
            "bar_polish": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.10, 0.68, 0.48, 0.90),
            "timer": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.06, 0.09, 0.16, 1.0),
            "label": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.28, 0.33, 0.41, 1.0),
            "label_lock": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.71, 0.33, 0.04, 1.0),
            "toast_ok": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.06, 0.09, 0.16, 1.0),
            "toast_warn": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.72, 0.32, 0.04, 1.0),
            "finish_bg": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.06, 0.09, 0.16, 0.96),
            "finish_fg": NSColor.whiteColor(),
            "cancel_bg": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.88, 0.91, 0.94, 0.95),
            "cancel_fg": NSColor.colorWithCalibratedRed_green_blue_alpha_(0.28, 0.33, 0.41, 1.0),
        }

    def _ensure_panel(self) -> Any:
        if self._panel is not None:
            return self._panel

        from AppKit import (
            NSBackingStoreBuffered,
            NSColor,
            NSFont,
            NSLineBreakByTruncatingTail,
            NSMakeRect,
            NSScreenSaverWindowLevel,
            NSTextField,
            NSWindowCollectionBehaviorCanJoinAllSpaces,
            NSWindowCollectionBehaviorFullScreenAuxiliary,
            NSWindowCollectionBehaviorStationary,
            NSWindowStyleMaskBorderless,
            NSWindowStyleMaskNonactivatingPanel,
        )

        PanelCls, SurfaceCls, ShapeCls, PillBtnCls, TargetCls = _define_non_activating_panel_classes()
        cfg = self._store.config
        x, y = clamp_hud_origin_to_visible_frames(
            cfg.hud_x, cfg.hud_y, _query_macos_visible_frames()
        )

        style = NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
        panel = PanelCls.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(x, y, HUD_WIDTH, HUD_HEIGHT),
            style,
            NSBackingStoreBuffered,
            False,
        )
        panel.setFloatingPanel_(True)
        panel.setLevel_(NSScreenSaverWindowLevel)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setHidesOnDeactivate_(False)
        panel.setBecomesKeyOnlyIfNeeded_(True)
        panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorFullScreenAuxiliary
            | NSWindowCollectionBehaviorStationary
        )

        surface = SurfaceCls.alloc().initWithFrame_(NSMakeRect(0.0, 0.0, HUD_WIDTH, HUD_HEIGHT))
        surface._hud_owner = self
        surface._is_dark_theme = self._is_dark()
        self._surface_view = surface

        # Coral-red recording indicator dot (8x8 vector circle)
        dot = ShapeCls.alloc().initWithFrame_(NSMakeRect(16.0, (HUD_HEIGHT - 8.0) * 0.5, 8.0, 8.0))
        surface.addSubview_(dot)
        self._rec_dot = dot

        # 6-bar crisp dynamic audio waveform
        self._bars.clear()
        for idx in range(6):
            bx = 31.0 + idx * 5.6
            bar = ShapeCls.alloc().initWithFrame_(NSMakeRect(bx, (HUD_HEIGHT - 10.0) * 0.5, 2.8, 10.0))
            surface.addSubview_(bar)
            self._bars.append(bar)

        timer_lbl = NSTextField.labelWithString_("00:00")
        timer_lbl.setFrame_(NSMakeRect(68.0, 11.5, 44.0, 20.0))
        timer_lbl.setFont_(NSFont.monospacedDigitSystemFontOfSize_weight_(12.5, 0.35))
        surface.addSubview_(timer_lbl)
        self._timer_label = timer_lbl

        status_lbl = NSTextField.labelWithString_("正在收音…")
        status_lbl.setFrame_(NSMakeRect(114.0, 11.5, 132.0, 20.0))
        status_lbl.setFont_(NSFont.systemFontOfSize_weight_(12.0, 0.2))
        if hasattr(status_lbl, "setLineBreakMode_"):
            status_lbl.setLineBreakMode_(NSLineBreakByTruncatingTail)
        surface.addSubview_(status_lbl)
        self._status_label = status_lbl

        target = TargetCls.alloc().init()
        target._hud_owner = self
        self._btn_target = target

        finish_btn = PillBtnCls.alloc().initWithFrame_(NSMakeRect(250.0, 10.0, 58.0, 26.0))
        finish_btn.setBordered_(False)
        finish_btn.setTarget_(target)
        finish_btn.setAction_("onFinishClicked:")
        finish_btn.setRefusesFirstResponder_(True)
        surface.addSubview_(finish_btn)
        self._finish_btn = finish_btn

        cancel_btn = PillBtnCls.alloc().initWithFrame_(NSMakeRect(313.0, 10.0, 26.0, 26.0))
        cancel_btn.setBordered_(False)
        cancel_btn.setTarget_(target)
        cancel_btn.setAction_("onCancelClicked:")
        cancel_btn.setRefusesFirstResponder_(True)
        surface.addSubview_(cancel_btn)
        self._cancel_btn = cancel_btn

        panel.setContentView_(surface)
        self._panel = panel
        self.apply_theme()
        return panel

    def apply_theme(self) -> None:
        """Apply active White Ceramic (`light`) or Dark Space (`dark`) Scheme-D palette live."""
        if self._panel is None or self._surface_view is None:
            return
        pal = self._palette()
        self._surface_view._is_dark_theme = self._is_dark()
        self._surface_view.setNeedsDisplay_(True)

        if self._rec_dot is not None:
            if self._is_recording_mode:
                self._rec_dot._fill_color = pal["dot_rec"]
            elif self._processing_stage == "polish":
                self._rec_dot._fill_color = pal["dot_polish"]
            else:
                self._rec_dot._fill_color = pal["dot_proc"]
            self._rec_dot.setNeedsDisplay_(True)

        bar_col = (
            pal["bar"]
            if self._is_recording_mode or not self._processing_stage
            else (pal["bar_polish"] if self._processing_stage == "polish" else pal["bar_proc"])
        )
        for bar in self._bars:
            bar._fill_color = bar_col
            bar.setNeedsDisplay_(True)

        if self._timer_label is not None:
            self._timer_label.setTextColor_(pal["timer"])

        if self._status_label is not None:
            if not self._is_recording_mode and self._timer_label is not None and self._timer_label.isHidden():
                self._status_label.setTextColor_(pal["toast_warn"] if self._is_warn_toast else pal["toast_ok"])
            elif self._is_locked_away:
                self._status_label.setTextColor_(pal["label_lock"])
            else:
                self._status_label.setTextColor_(pal["label"])

        if self._finish_btn is not None:
            self._finish_btn._bg_color = pal["finish_bg"]
            self._finish_btn.setAttributedTitle_(
                _make_centered_attr_title("✓ 完成", pal["finish_fg"], 11.5, 0.3)
            )
            self._finish_btn.setNeedsDisplay_(True)

        if self._cancel_btn is not None:
            self._cancel_btn._bg_color = pal["cancel_bg"]
            self._cancel_btn.setAttributedTitle_(
                _make_centered_attr_title("✕", pal["cancel_fg"], 11.5, 0.25)
            )
            self._cancel_btn.setNeedsDisplay_(True)

        try:
            self._panel.invalidateShadow()
        except Exception:
            pass

    def persist_dragged_origin(self, x: float, y: float) -> None:
        self._store.update(lambda c: setattr(c, "hud_x", round(x, 1)) or setattr(c, "hud_y", round(y, 1)))

    def reset_to_default_position(self) -> None:
        self._store.update(lambda c: setattr(c, "hud_x", None) or setattr(c, "hud_y", None))
        if self._panel is not None:
            from AppKit import NSMakePoint

            dx, dy = clamp_hud_origin_to_visible_frames(None, None, _query_macos_visible_frames())
            self._panel.setFrameOrigin_(NSMakePoint(dx, dy))

    def trigger_finish(self) -> None:
        self._on_finish_clicked()

    def trigger_cancel(self) -> None:
        self._on_cancel_clicked()

    def show_recording(self, origin_app_name: str) -> None:
        from AppKit import NSMakeRect
        from Foundation import NSTimer

        panel = self._ensure_panel()
        self._cancel_timers()
        self._is_recording_mode = True
        self._processing_stage = ""
        self._is_locked_away = False
        self._pulse_high = True
        self._origin_app_name = origin_app_name
        self._record_start_ts = time.monotonic()

        self._rec_dot.setHidden_(False)
        self._timer_label.setHidden_(False)
        self._timer_label.setStringValue_("00:00")
        self._status_label.setFrame_(NSMakeRect(114.0, 11.5, 132.0, 20.0))
        self._status_label.setStringValue_(origin_app_name)
        self._finish_btn.setHidden_(False)
        self._cancel_btn.setHidden_(False)
        for bar in self._bars:
            bar.setHidden_(False)
        self.apply_theme()

        def _tick(_t: Any) -> None:
            if not self._is_recording_mode:
                return
            elapsed = max(0, int(time.monotonic() - self._record_start_ts))
            mm, ss = divmod(elapsed, 60)
            self._timer_label.setStringValue_(f"{mm:02d}:{ss:02d}")
            self._pulse_high = not self._pulse_high
            if self._rec_dot is not None:
                pal = self._palette()
                self._rec_dot._fill_color = pal["dot_rec"] if self._pulse_high else pal["dot_rec_dim"]
                self._rec_dot.setNeedsDisplay_(True)

        self._clock_timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(0.55, True, _tick)
        panel.orderFrontRegardless()

    def update_origin_lock_badge(self, origin_app_name: str, switched_away: bool) -> None:
        if self._panel is None or not self._is_recording_mode:
            return
        self._is_locked_away = switched_away
        pal = self._palette()
        if switched_away:
            self._status_label.setTextColor_(pal["label_lock"])
            self._status_label.setStringValue_(f"📌 {origin_app_name}")
        else:
            self._status_label.setTextColor_(pal["label"])
            self._status_label.setStringValue_(origin_app_name)

    def update_audio_level(self, level: float) -> None:
        if self._panel is None or not self._is_recording_mode:
            return
        from AppKit import NSMakeRect

        clamped = max(0.06, min(1.0, float(level)))
        self._wave_history.pop(0)
        self._wave_history.append(clamped)
        weights = (0.62, 0.85, 1.15, 1.05, 0.82, 0.60)
        for idx, bar in enumerate(self._bars):
            h = max(5.0, min(23.0, 5.0 + self._wave_history[idx] * 18.0 * weights[idx]))
            bx = 31.0 + idx * 5.6
            by = (HUD_HEIGHT - h) * 0.5
            bar.setFrame_(NSMakeRect(bx, by, 2.8, h))

    def show_processing(self, stage: str = "asr") -> None:
        """Display animated two-stage post-recording progress ('asr' -> 'polish') while keeping `✕` Cancel active."""
        from AppKit import NSMakeRect
        from Foundation import NSTimer

        panel = self._ensure_panel()
        self._is_recording_mode = False
        self._is_locked_away = False
        self._processing_stage = "polish" if stage == "polish" else "asr"

        if self._clock_timer is not None:
            try:
                self._clock_timer.invalidate()
            except Exception:
                pass
            self._clock_timer = None
        if self._toast_timer is not None:
            try:
                self._toast_timer.invalidate()
            except Exception:
                pass
            self._toast_timer = None

        pal = self._palette()
        is_polish = self._processing_stage == "polish"
        dot_color = pal["dot_polish"] if is_polish else pal["dot_proc"]
        bar_color = pal["bar_polish"] if is_polish else pal["bar_proc"]

        self._rec_dot.setHidden_(False)
        self._rec_dot._fill_color = dot_color
        self._rec_dot.setNeedsDisplay_(True)

        for bar in self._bars:
            bar.setHidden_(False)
            bar._fill_color = bar_color
            bar.setNeedsDisplay_(True)

        self._timer_label.setHidden_(True)
        self._status_label.setFrame_(NSMakeRect(72.0, 11.5, 232.0, 20.0))
        self._status_label.setTextColor_(pal["timer"] if is_polish else pal["label"])
        self._status_label.setStringValue_(
            "已识别 · 正在校对措辞…" if is_polish else "正在识别语音…"
        )
        self._finish_btn.setHidden_(True)
        self._cancel_btn.setHidden_(False)

        if self._proc_timer is None:
            def _wave_step(_t: Any) -> None:
                if self._is_recording_mode or not self._processing_stage:
                    return
                now = time.monotonic()
                speed = 7.2 if self._processing_stage == "polish" else 5.6
                weights = (0.52, 0.80, 1.00, 0.96, 0.78, 0.52)
                for idx, bar in enumerate(self._bars):
                    wave = 0.5 + 0.5 * math.sin(now * speed - idx * 0.75)
                    eff = 0.28 + 0.62 * (0.45 * weights[idx] + 0.55 * wave)
                    h = max(5.5, min(22.0, 5.0 + eff * 16.5))
                    bx = 31.0 + idx * 5.6
                    by = (HUD_HEIGHT - h) * 0.5
                    bar.setFrame_(NSMakeRect(bx, by, 2.8, h))

            self._proc_timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
                0.042, True, _wave_step
            )

        panel.orderFrontRegardless()

    def show_toast(self, badge: str, message: str, duration_sec: float = 1.8, is_warn: bool = False) -> None:
        from Foundation import NSTimer

        if self._is_recording_mode:
            return
        panel = self._ensure_panel()
        self._processing_stage = ""
        self._cancel_timers()
        self._is_warn_toast = is_warn
        self._rec_dot.setHidden_(True)
        for bar in self._bars:
            bar.setHidden_(True)
        self._timer_label.setHidden_(True)
        self._finish_btn.setHidden_(True)
        self._cancel_btn.setHidden_(True)

        self.apply_theme()
        pal = self._palette()
        prefix = "⚠️ " if is_warn else "✓ "
        full = f"{prefix}{badge}：{message}" if message else f"{prefix}{badge}"
        self._status_label.setFrameOrigin_((18.0, 11.5))
        self._status_label.setFrameSize_((HUD_WIDTH - 36.0, 20.0))
        self._status_label.setTextColor_(pal["toast_warn"] if is_warn else pal["toast_ok"])
        self._status_label.setStringValue_(full)
        panel.orderFrontRegardless()

        def _hide(_t: Any) -> None:
            self.hide()

        self._toast_timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
            max(0.8, duration_sec), False, _hide
        )

    def hide(self) -> None:
        from AppKit import NSMakeRect

        self._is_recording_mode = False
        self._processing_stage = ""
        self._is_locked_away = False
        self._cancel_timers()
        if self._panel is not None:
            pal = self._palette()
            self._panel.orderOut_(None)
            self._status_label.setFrame_(NSMakeRect(114.0, 11.5, 132.0, 20.0))
            self._status_label.setTextColor_(pal["label"])

    def _cancel_timers(self) -> None:
        for attr in ("_clock_timer", "_proc_timer", "_toast_timer"):
            t = getattr(self, attr, None)
            if t is not None:
                try:
                    t.invalidate()
                except Exception:
                    pass
                setattr(self, attr, None)
