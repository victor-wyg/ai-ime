"""L4 Deep macOS Accessibility Focus Inspector, Chromium Cold-Wake & Cross-Window Origin Anchor.

Constitutional Layer: L4 (System Accessibility Primitive — imports ONLY `ai_ime.foundation`).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any

from ai_ime.foundation import FocusLockMode

logger = logging.getLogger(__name__)

DIRECT_EDITABLE_ROLES = frozenset(
    {
        "AXTextField",
        "AXTextArea",
        "AXSearchField",
        "AXComboBox",
    }
)

NON_EDITABLE_CONTROL_ROLES = frozenset(
    {
        "AXButton",
        "AXCheckBox",
        "AXRadioButton",
        "AXPopUpButton",
        "AXMenuButton",
        "AXMenuItem",
        "AXSlider",
        "AXToolbar",
        "AXTabGroup",
        "AXImage",
        "AXScrollBar",
    }
)

TERMINAL_BUNDLE_IDS = frozenset(
    {
        "com.apple.Terminal",
        "com.googlecode.iterm2",
        "dev.warp.Warp-Stable",
        "com.mitchellh.ghostty",
        "net.kovidgoyal.kitty",
        "org.alacritty",
        "com.github.wez.wezterm",
    }
)

CHROMIUM_FAMILY_PREFIXES = (
    "com.google.Chrome",
    "com.google.antigravity",
    "com.microsoft.VSCode",
    "com.todesktop.",
    "com.brave.Browser",
    "company.thebrowser.Browser",
    "com.microsoft.edgemac",
    "com.electron.",
    "md.obsidian",
    "com.tinyspeck.slackmacgap",
    "com.larksuite.",
    "com.bytedance.feishu",
)

MAX_ANCESTOR_CLIMB = 8
MAX_SHADOW_DESCEND_DEPTH = 4


@dataclass(frozen=True)
class FocusInspection:
    """Snapshot of the currently focused UI element and its origin anchor handles."""

    ax_trusted: bool
    app_name: str
    bundle_id: str
    pid: int
    role: str
    subrole: str
    is_editable: bool
    reason: str
    ax_app_element: Any = None
    ax_window_element: Any = None
    ax_focused_element: Any = None
    ax_editable_anchor: Any = None


def check_accessibility_trusted(prompt: bool = False) -> bool:
    """Query macOS TCC Accessibility trust status (optionally triggering system prompt)."""
    try:
        from ApplicationServices import AXIsProcessTrusted, AXIsProcessTrustedWithOptions

        if not prompt:
            return bool(AXIsProcessTrusted())
        return bool(AXIsProcessTrustedWithOptions({"AXTrustedCheckOptionPrompt": True}))
    except Exception:
        return False


def _ax_get_attr(element: Any, attr_name: str) -> tuple[bool, Any]:
    if element is None:
        return False, None
    try:
        from ApplicationServices import AXUIElementCopyAttributeValue, kAXErrorSuccess

        err, value = AXUIElementCopyAttributeValue(element, attr_name, None)
        if err == kAXErrorSuccess:
            return True, value
    except Exception:
        pass
    return False, None


def _ax_is_settable(element: Any, attr_name: str) -> bool:
    if element is None:
        return False
    try:
        from ApplicationServices import AXUIElementIsAttributeSettable, kAXErrorSuccess

        err, settable = AXUIElementIsAttributeSettable(element, attr_name, None)
        return err == kAXErrorSuccess and bool(settable)
    except Exception:
        return False


def _ax_set_attr(element: Any, attr_name: str, value: Any) -> bool:
    if element is None:
        return False
    try:
        from ApplicationServices import AXUIElementSetAttributeValue, kAXErrorSuccess

        err = AXUIElementSetAttributeValue(element, attr_name, value)
        return err == kAXErrorSuccess
    except Exception:
        return False


def _ax_elements_equal(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    if a is b:
        return True
    try:
        from Foundation import CFEqual

        return bool(CFEqual(a, b))
    except Exception:
        return a == b


def _extract_cfrange_length(ax_range_val: Any) -> tuple[bool, int]:
    """Decode an AXValue CFRange if available, returning (has_valid_range, selection_length)."""
    if ax_range_val is None:
        return False, -1
    # Test doubles may expose `.location` and `.length` directly
    if hasattr(ax_range_val, "length") and hasattr(ax_range_val, "location"):
        try:
            return True, int(ax_range_val.length)
        except Exception:
            pass
    try:
        from ApplicationServices import AXValueGetType, AXValueGetValue, kAXValueCFRangeType

        if AXValueGetType(ax_range_val) == kAXValueCFRangeType:
            ok, rng = AXValueGetValue(ax_range_val, kAXValueCFRangeType, None)
            if ok and rng is not None:
                length = int(getattr(rng, "length", rng[1]))
                return True, length
    except Exception:
        pass
    return False, -1


def _is_element_disabled(element: Any) -> bool:
    ok, enabled = _ax_get_attr(element, "AXEnabled")
    return ok and (enabled is False)


def _has_explicit_editable_flag(element: Any) -> bool:
    for attr in ("AXEditable", "AXIsEditable"):
        ok, val = _ax_get_attr(element, attr)
        if ok and bool(val):
            return True
    return False


def _descend_shadow_or_inner_focused(element: Any, depth: int = 0) -> Any:
    """Resolve inner focused textarea/input inside Shadow DOM or composite web containers."""
    if element is None or depth >= MAX_SHADOW_DESCEND_DEPTH:
        return element

    ok_f, inner_focused = _ax_get_attr(element, "AXFocusedUIElement")
    if ok_f and inner_focused is not None and not _ax_elements_equal(inner_focused, element):
        return _descend_shadow_or_inner_focused(inner_focused, depth + 1)

    ok_c, children = _ax_get_attr(element, "AXChildren")
    if ok_c and isinstance(children, (list, tuple)):
        for child in children[:24]:
            ok_cf, is_focused = _ax_get_attr(child, "AXFocused")
            if ok_cf and bool(is_focused):
                return _descend_shadow_or_inner_focused(child, depth + 1)
    return element


def _evaluate_editability(focused_el: Any, bundle_id: str) -> tuple[bool, str, Any]:
    """Determine (is_editable, reason, editable_anchor_element) for a focused AX element."""
    if focused_el is None:
        if bundle_id in TERMINAL_BUNDLE_IDS:
            return True, "terminal_bundle_allowlist", None
        return False, "no_focused_element", None

    target = _descend_shadow_or_inner_focused(focused_el)
    if _is_element_disabled(target):
        return False, "disabled_control", None

    _, role_raw = _ax_get_attr(target, "AXRole")
    _, subrole_raw = _ax_get_attr(target, "AXSubrole")
    role = str(role_raw or "")

    if role in NON_EDITABLE_CONTROL_ROLES:
        return False, f"non_editable_role:{role}", None

    if role in DIRECT_EDITABLE_ROLES or str(subrole_raw or "") in ("AXSearchField", "AXSecureTextField"):
        return True, f"direct_editable_role:{role}", target

    if _has_explicit_editable_flag(target):
        return True, "explicit_ax_editable", target

    if _ax_is_settable(target, "AXValue"):
        return True, "settable_ax_value", target

    # WebArea caret vs static read-only text selection refinement (FEAT-02)
    if role == "AXWebArea":
        if _has_explicit_editable_flag(target):
            return True, "editable_webarea", target
        ok_m, marker_range = _ax_get_attr(target, "AXSelectedTextMarkerRange")
        ok_r, sel_range = _ax_get_attr(target, "AXSelectedTextRange")
        has_rng, rng_len = _extract_cfrange_length(sel_range) if ok_r else (False, -1)
        if _ax_is_settable(target, "AXSelectedText") and (
            (has_rng and rng_len == 0) or (ok_m and marker_range is not None and not has_rng)
        ):
            return True, "webarea_active_caret", target
        return False, "readonly_webarea_or_static_selection", None

    # Climb up to 8 ancestor levels for rich-text contenteditable containers (Notion/Feishu/ProseMirror/Monaco)
    ok_anc, editable_anc = _ax_get_attr(target, "AXEditableAncestor")
    if ok_anc and editable_anc is not None and not _is_element_disabled(editable_anc):
        return True, "ax_editable_ancestor_attr", editable_anc

    curr = target
    for level in range(1, MAX_ANCESTOR_CLIMB + 1):
        ok_p, parent = _ax_get_attr(curr, "AXParent")
        if not ok_p or parent is None or _ax_elements_equal(parent, curr):
            break
        if _is_element_disabled(parent):
            return False, "disabled_ancestor", None
        _, p_role_raw = _ax_get_attr(parent, "AXRole")
        p_role = str(p_role_raw or "")
        if p_role in ("AXApplication", "AXWindow"):
            break
        if p_role in DIRECT_EDITABLE_ROLES or _has_explicit_editable_flag(parent):
            return True, f"climbed_editable_ancestor_L{level}", parent
        if p_role != "AXWebArea" and _ax_is_settable(parent, "AXValue"):
            return True, f"climbed_settable_ancestor_L{level}", parent
        curr = parent

    if bundle_id in TERMINAL_BUNDLE_IDS:
        return True, "terminal_bundle_allowlist", target

    return False, f"non_editable_element:{role or 'unknown'}", None


def _is_chromium_family(bundle_id: str) -> bool:
    return any(bundle_id.startswith(prefix) for prefix in CHROMIUM_FAMILY_PREFIXES)


def _wake_chromium_ax_tree_and_poll(app_el: Any, poll_attempts: int = 4, sleep_sec: float = 0.025) -> Any:
    """Wake lazy Chromium/Electron renderer accessibility tree on cold start (FEAT-02)."""
    _ax_set_attr(app_el, "AXManualAccessibility", True)
    _ax_set_attr(app_el, "AXEnhancedUserInterface", True)
    for _ in range(poll_attempts):
        time.sleep(sleep_sec)
        ok_f, focused = _ax_get_attr(app_el, "AXFocusedUIElement")
        if ok_f and focused is not None:
            _, role = _ax_get_attr(focused, "AXRole")
            if str(role or "") not in ("", "AXWindow", "AXApplication"):
                return focused
    ok_last, focused_last = _ax_get_attr(app_el, "AXFocusedUIElement")
    return focused_last if ok_last else None


def _get_frontmost_app_info() -> tuple[str, str, int]:
    try:
        from AppKit import NSWorkspace

        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is None:
            return "", "", 0
        name = str(front.localizedName() or "")
        bid = str(front.bundleIdentifier() or "")
        pid = int(front.processIdentifier() or 0)
        return name, bid, pid
    except Exception:
        return "", "", 0


def inspect_focused_target() -> FocusInspection:
    """Inspect the currently active macOS application and focused UI element."""
    app_name, bundle_id, pid = _get_frontmost_app_info()
    trusted = check_accessibility_trusted(prompt=False)
    if not trusted:
        return FocusInspection(
            ax_trusted=False,
            app_name=app_name,
            bundle_id=bundle_id,
            pid=pid,
            role="",
            subrole="",
            is_editable=False,
            reason="missing_accessibility_permission",
        )

    if pid <= 0:
        return FocusInspection(
            ax_trusted=True,
            app_name=app_name,
            bundle_id=bundle_id,
            pid=pid,
            role="",
            subrole="",
            is_editable=False,
            reason="no_frontmost_application",
        )

    try:
        from ApplicationServices import AXUIElementCreateApplication

        app_el = AXUIElementCreateApplication(pid)
    except Exception:
        return FocusInspection(
            ax_trusted=True,
            app_name=app_name,
            bundle_id=bundle_id,
            pid=pid,
            role="",
            subrole="",
            is_editable=False,
            reason="ax_application_create_failed",
        )

    _, win_el = _ax_get_attr(app_el, "AXFocusedWindow")
    ok_f, focused_el = _ax_get_attr(app_el, "AXFocusedUIElement")
    role_initial = str(_ax_get_attr(focused_el, "AXRole")[1] or "") if ok_f and focused_el is not None else ""

    if _is_chromium_family(bundle_id) and (
        not ok_f or focused_el is None or role_initial in ("", "AXWindow", "AXApplication")
    ):
        focused_el = _wake_chromium_ax_tree_and_poll(app_el)

    resolved_leaf = _descend_shadow_or_inner_focused(focused_el)
    role = str(_ax_get_attr(resolved_leaf, "AXRole")[1] or "") if resolved_leaf is not None else ""
    subrole = str(_ax_get_attr(resolved_leaf, "AXSubrole")[1] or "") if resolved_leaf is not None else ""

    editable, reason, anchor = _evaluate_editability(resolved_leaf, bundle_id)
    if editable and win_el is None and resolved_leaf is not None:
        _, win_el = _ax_get_attr(resolved_leaf, "AXWindow")

    return FocusInspection(
        ax_trusted=True,
        app_name=app_name,
        bundle_id=bundle_id,
        pid=pid,
        role=role,
        subrole=subrole,
        is_editable=editable,
        reason=reason,
        ax_app_element=app_el,
        ax_window_element=win_el,
        ax_focused_element=resolved_leaf,
        ax_editable_anchor=anchor,
    )


def is_origin_frontmost(origin: FocusInspection) -> bool:
    """Return True if the origin anchored application is still the frontmost active app."""
    _, _, current_pid = _get_frontmost_app_info()
    return origin.pid > 0 and current_pid == origin.pid


def _is_process_and_window_alive(origin: FocusInspection) -> bool:
    """Verify that the anchored origin application process AND origin window still exist."""
    if origin.pid <= 0:
        return False

    try:
        from AppKit import NSRunningApplication

        running_app = NSRunningApplication.runningApplicationWithProcessIdentifier_(origin.pid)
        if running_app is None or bool(running_app.isTerminated()):
            return False
    except Exception:
        return False

    if origin.ax_window_element is not None:
        ok_role, win_role = _ax_get_attr(origin.ax_window_element, "AXRole")
        if not ok_role or not win_role:
            return False
        # Verify window is still listed among application's open AXWindows if exposed
        if origin.ax_app_element is not None:
            ok_wins, win_list = _ax_get_attr(origin.ax_app_element, "AXWindows")
            if ok_wins and isinstance(win_list, (list, tuple)):
                if not any(_ax_elements_equal(w, origin.ax_window_element) for w in win_list):
                    return False

    return True


def restore_focus_to_origin(origin: FocusInspection, settle_timeout_sec: float = 0.35) -> bool:
    """Reactivate origin application/window and verify focus returns to original leaf or shared editable ancestor."""
    if not _is_process_and_window_alive(origin):
        return False

    try:
        from AppKit import NSApplicationActivateIgnoringOtherApps, NSRunningApplication

        running_app = NSRunningApplication.runningApplicationWithProcessIdentifier_(origin.pid)
        if running_app is None or bool(running_app.isTerminated()):
            return False
        running_app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
    except Exception:
        return False

    if origin.ax_window_element is not None:
        _ax_set_attr(origin.ax_window_element, "AXMain", True)
        _ax_set_attr(origin.ax_window_element, "AXFocused", True)

    if origin.ax_focused_element is not None:
        _ax_set_attr(origin.ax_focused_element, "AXFocused", True)

    deadline = time.monotonic() + max(0.05, settle_timeout_sec)
    while time.monotonic() <= deadline:
        current = inspect_focused_target()
        if current.pid == origin.pid and current.is_editable:
            # Exact leaf match OR rerendered leaf sharing the same contenteditable ancestor anchor (FEAT-03)
            if origin.ax_focused_element is not None and _ax_elements_equal(
                current.ax_focused_element, origin.ax_focused_element
            ):
                return True
            if origin.ax_editable_anchor is not None and (
                _ax_elements_equal(current.ax_editable_anchor, origin.ax_editable_anchor)
                or _ax_elements_equal(current.ax_focused_element, origin.ax_editable_anchor)
            ):
                return True
            if origin.ax_window_element is not None and _ax_elements_equal(
                current.ax_window_element, origin.ax_window_element
            ):
                return True
            if origin.ax_window_element is None:
                return True
        time.sleep(0.025)

    return False


@dataclass(frozen=True)
class DeliveryDecision:
    """Routing verdict produced before atomic paste."""

    should_paste: bool
    target_app_name: str
    fallback_reason: str = ""


def resolve_delivery_target(
    origin: FocusInspection | None,
    mode: FocusLockMode,
    *,
    require_editable: bool = True,
) -> DeliveryDecision:
    """Route final dictated text according to `lock_origin` vs `follow_current` and window liveness (FEAT-03)."""
    current = inspect_focused_target()

    if mode == "follow_current":
        if current.is_editable or not require_editable:
            return DeliveryDecision(should_paste=True, target_app_name=current.app_name or "当前窗口")
        # Current window is read-only (e.g. PDF/docs); intelligently fall back to origin anchor!
        if origin is not None and origin.is_editable:
            if restore_focus_to_origin(origin):
                return DeliveryDecision(should_paste=True, target_app_name=origin.app_name)
            return DeliveryDecision(
                should_paste=False,
                target_app_name=origin.app_name,
                fallback_reason="origin_window_closed_or_unreachable",
            )
        return DeliveryDecision(
            should_paste=False,
            target_app_name=current.app_name,
            fallback_reason="current_focus_readonly",
        )

    # Default: lock_origin
    if origin is None:
        if current.is_editable or not require_editable:
            return DeliveryDecision(should_paste=True, target_app_name=current.app_name)
        return DeliveryDecision(
            should_paste=False,
            target_app_name=current.app_name,
            fallback_reason="no_origin_anchor",
        )

    if current.pid == origin.pid and current.is_editable:
        if origin.ax_window_element is None or _ax_elements_equal(
            current.ax_window_element, origin.ax_window_element
        ):
            return DeliveryDecision(should_paste=True, target_app_name=origin.app_name)

    if restore_focus_to_origin(origin):
        return DeliveryDecision(should_paste=True, target_app_name=origin.app_name)

    return DeliveryDecision(
        should_paste=False,
        target_app_name=origin.app_name,
        fallback_reason="origin_window_closed_or_unreachable",
    )
