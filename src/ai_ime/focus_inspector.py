"""L4 Deep macOS Accessibility Focus Inspector, Multi-Framework Lazy AX Wakeup & Opaque Canvas Detection.

Constitutional Layer: L4 (System Accessibility Primitive — imports ONLY `ai_ime.foundation`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
from pathlib import Path
import plistlib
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
        "AXDateField",
        "AXTimeField",
    }
)

EDITABLE_SUBROLES = frozenset(
    {
        "AXSearchField",
        "AXSecureTextField",
        "AXTextInput",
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
        "AXMenu",
        "AXMenuBar",
        "AXMenuBarItem",
        "AXSlider",
        "AXToolbar",
        "AXTabGroup",
        "AXImage",
        "AXScrollBar",
        "AXColorWell",
        "AXProgressIndicator",
        "AXIncrementor",
        "AXDisclosureTriangle",
    }
)

READONLY_DOCUMENT_OR_LIST_ROLES = frozenset(
    {
        "AXStaticText",
        "AXTable",
        "AXOutline",
        "AXList",
        "AXBrowser",
        "AXDesktopGroup",
    }
)

CONTAINER_TRAVERSAL_ROLES = frozenset(
    {
        "AXWindow",
        "AXGroup",
        "AXSplitGroup",
        "AXScrollArea",
        "AXUnknown",
        "AXLayoutArea",
        "AXSheet",
        "AXWebArea",
    }
)

COARSE_SHELL_ROLES = frozenset(
    {
        "",
        "AXApplication",
        "AXWindow",
        "AXGroup",
        "AXUnknown",
        "AXSplitGroup",
        "AXScrollArea",
        "AXLayoutArea",
        "AXSheet",
    }
)

WINDOW_CHROME_SUBROLES = frozenset(
    {
        "AXCloseButton",
        "AXMinimizeButton",
        "AXZoomButton",
        "AXFullScreenButton",
        "AXToolbarButton",
        "AXDocumentIcon",
        "AXProxyIcon",
    }
)

EMPTY_CANVAS_VIEW_ROLES = frozenset(
    {
        "AXUnknown",
        "AXGroup",
        "AXLayoutArea",
    }
)

EDITABLE_DOM_CLASSES = frozenset(
    {
        "cm-content",
        "ProseMirror",
        "xterm-helper-textarea",
        "xterm-screen",
        "monaco-mouse-cursor-text",
        "ace_text-input",
        "ql-editor",
        "lexical-editor",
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

CUSTOM_CANVAS_BUNDLE_PREFIXES = (
    "org.blenderfoundation.blender",
    "org.godotengine.",
    "com.unity3d.",
    "com.epicgames.",
    "dev.zed.",
    "org.gnu.Emacs",
    "com.sublimetext.",
    "com.sublimemerge.",
    "com.neovide.",
    "com.qvacua.VimR",
    "org.vim.MacVim",
    "com.raphamorim.rio",
    "co.zeit.hyper",
    "org.tabby",
    "dev.commandline.waveterm",
    "org.kicad.",
    "org.freecad.",
    "com.sidefx.",
    "com.autodesk.",
    "net.maxon.",
    "com.blackmagic-design.",
    "ca.derivative.",
    "org.krita",
    "org.gimp.",
    "org.inkscape.",
    "org.xquartz.",
    "com.codeweavers.",
    "org.winehq.",
    "com.microsoft.rdc.",
    "com.parallels.",
    "com.vmware.fusion",
    "com.utmapp.UTM",
    "com.apple.ScreenSharing",
    "tv.parsec.",
    "com.moonlight-stream.",
)

SYSTEM_NON_CANVAS_BUNDLE_IDS = frozenset(
    {
        "com.apple.finder",
        "com.apple.dock",
        "com.apple.loginwindow",
        "com.apple.systemuiserver",
        "com.apple.controlcenter",
        "com.apple.notificationcenterui",
        "com.apple.Wallpaper",
        "com.apple.Preview",
        "com.apple.Photos",
        "com.apple.QuickTimePlayerX",
    }
)

CHROMIUM_FAMILY_PREFIXES = (
    "com.google.Chrome",
    "com.google.antigravity",
    "com.microsoft.VSCode",
    "com.todesktop.",
    "com.cursor.",
    "com.deepseek.",
    "com.openai.",
    "com.brave.Browser",
    "company.thebrowser.Browser",
    "com.microsoft.edgemac",
    "com.electron.",
    "md.obsidian",
    "notion.id",
    "com.notion.",
    "com.linear",
    "com.figma.",
    "com.hnc.Discord",
    "com.discordapp.",
    "com.postmanlabs.",
    "com.cherry-ai.",
    "xyz.chatboxapp.",
    "ai.lmstudio.",
    "com.tinyspeck.slackmacgap",
    "com.larksuite.",
    "com.bytedance.feishu",
    "org.mozilla.",
    "com.jetbrains.",
)

LAZY_AX_PRINCIPAL_CLASSES = frozenset(
    {
        "AtomApplication",
        "BrowserCrApplication",
        "CEFApplication",
    }
)

MAX_ANCESTOR_CLIMB = 8
MAX_SHADOW_DESCEND_DEPTH = 6
MAX_CONTAINER_BFS_DEPTH = 6
MAX_CONTAINER_BFS_NODES = 48

_BUNDLE_FRAMEWORK_CACHE: dict[tuple[int, str], str] = {}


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


def _has_editable_dom_class(element: Any) -> bool:
    ok, classes = _ax_get_attr(element, "AXDOMClassList")
    if not ok or not isinstance(classes, (list, tuple, set, frozenset)):
        return False
    return any(str(cls_name) in EDITABLE_DOM_CLASSES for cls_name in classes)


def _is_custom_canvas_bundle(bundle_id: str) -> bool:
    return bool(bundle_id) and any(
        bundle_id.startswith(prefix) for prefix in CUSTOM_CANVAS_BUNDLE_PREFIXES
    )


def _classify_framework_entry(name_lower: str) -> str:
    if any(tok in name_lower for tok in ("electron", "chromium", "cef", "codex framework", "nwjs")):
        return "chromium_electron"
    if "flutter" in name_lower:
        return "flutter"
    if name_lower.startswith(("qtcore", "qtgui", "qtwidgets", "qtquick")):
        return "qt"
    if name_lower.startswith(("sdl2", "sdl3", "libsdl", "libglfw", "glfw")):
        return "custom_canvas"
    return ""


def _inspect_app_bundle_dir(bundle_dir: Path) -> str:
    contents = bundle_dir / "Contents"
    plist_path = contents / "Info.plist"
    if plist_path.is_file():
        try:
            plist_data = plistlib.loads(plist_path.read_bytes())
            if isinstance(plist_data, dict):
                principal = str(plist_data.get("NSPrincipalClass") or "")
                if (
                    principal in LAZY_AX_PRINCIPAL_CLASSES
                    or principal.endswith("CrApplication")
                    or "ElectronAsarIntegrity" in plist_data
                ):
                    return "chromium_electron"
                if "JVMRuntime" in plist_data or "JVMOptions" in plist_data:
                    return "jvm"
        except Exception:
            pass

    fw_dir = contents / "Frameworks"
    if fw_dir.is_dir():
        try:
            for entry in fw_dir.iterdir():
                matched = _classify_framework_entry(entry.name.lower())
                if matched:
                    return matched
        except Exception:
            pass
    return ""


def _detect_bundle_framework(pid: int, bundle_id: str) -> str:
    if pid <= 0:
        return ""
    cache_key = (pid, bundle_id)
    cached = _BUNDLE_FRAMEWORK_CACHE.get(cache_key)
    if cached is not None:
        return cached

    detected = ""
    try:
        from AppKit import NSRunningApplication

        running = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        bundle_url = running.bundleURL() if running is not None else None
        bundle_path = str(bundle_url.path() or "") if bundle_url is not None else ""
        if bundle_path:
            detected = _inspect_app_bundle_dir(Path(bundle_path))
    except Exception:
        detected = ""

    if len(_BUNDLE_FRAMEWORK_CACHE) >= 256:
        _BUNDLE_FRAMEWORK_CACHE.clear()
    _BUNDLE_FRAMEWORK_CACHE[cache_key] = detected
    return detected


def _supports_manual_ax(app_el: Any) -> bool:
    ok, _ = _ax_get_attr(app_el, "AXManualAccessibility")
    return ok or _ax_is_settable(app_el, "AXManualAccessibility")


def _is_chromium_family(bundle_id: str) -> bool:
    return bool(bundle_id) and any(
        bundle_id.startswith(prefix) for prefix in CHROMIUM_FAMILY_PREFIXES
    )


def _is_chromium_or_electron_app(bundle_id: str, pid: int = 0, app_el: Any = None) -> bool:
    if _is_chromium_family(bundle_id) or _supports_manual_ax(app_el):
        return True
    return _detect_bundle_framework(pid, bundle_id) == "chromium_electron"


def _is_lazy_ax_app(bundle_id: str, pid: int = 0, app_el: Any = None) -> bool:
    if _is_chromium_family(bundle_id) or _supports_manual_ax(app_el):
        return True
    return _detect_bundle_framework(pid, bundle_id) in (
        "chromium_electron",
        "flutter",
        "qt",
        "jvm",
    )


def _contains_ax_element(seen: list[Any], candidate: Any) -> bool:
    return any(_ax_elements_equal(existing, candidate) for existing in seen)


def _descend_shadow_or_inner_focused(
    element: Any,
    depth: int = 0,
    _seen: list[Any] | None = None,
) -> Any:
    """Resolve inner focused textarea/input inside Shadow DOM or composite web containers."""
    if element is None or depth >= MAX_SHADOW_DESCEND_DEPTH:
        return element

    visited = list(_seen) if _seen is not None else []
    visited.append(element)

    ok_f, inner_focused = _ax_get_attr(element, "AXFocusedUIElement")
    if (
        ok_f
        and inner_focused is not None
        and not _contains_ax_element(visited, inner_focused)
    ):
        return _descend_shadow_or_inner_focused(inner_focused, depth + 1, visited)

    ok_c, children = _ax_get_attr(element, "AXChildren")
    if ok_c and isinstance(children, (list, tuple)):
        for child in children[:24]:
            if child is None or _contains_ax_element(visited, child):
                continue
            ok_cf, is_focused = _ax_get_attr(child, "AXFocused")
            if ok_cf and bool(is_focused):
                return _descend_shadow_or_inner_focused(child, depth + 1, visited)
    return element


def _is_allowed_system_wide_pid(focused_pid: int, expected_pid: int) -> bool:
    if focused_pid <= 0 or focused_pid == expected_pid:
        return True
    try:
        from AppKit import NSRunningApplication

        helper_app = NSRunningApplication.runningApplicationWithProcessIdentifier_(focused_pid)
        if helper_app is None:
            return True
        helper_bid = str(helper_app.bundleIdentifier() or "")
        if helper_bid.startswith(("com.apple.WebKit", "com.apple.ViewBridge")):
            return True
        # XPC / background UI helpers have non-Regular activationPolicy (!= 0)
        return int(helper_app.activationPolicy()) != 0
    except Exception:
        return False


def _query_system_wide_focused(expected_pid: int) -> Any:
    if expected_pid <= 0:
        return None
    try:
        from ApplicationServices import AXUIElementCreateSystemWide, AXUIElementGetPid

        sys_el = AXUIElementCreateSystemWide()
        ok, focused = _ax_get_attr(sys_el, "AXFocusedUIElement")
        if not ok or focused is None:
            return None
        err, f_pid = AXUIElementGetPid(focused, None)
        if err == 0 and not _is_allowed_system_wide_pid(int(f_pid or 0), expected_pid):
            return None
        return focused
    except Exception:
        return None


def _is_directly_editable_node(element: Any) -> bool:
    if element is None or _is_element_disabled(element):
        return False
    _, role_raw = _ax_get_attr(element, "AXRole")
    _, subrole_raw = _ax_get_attr(element, "AXSubrole")
    role = str(role_raw or "")
    if role in NON_EDITABLE_CONTROL_ROLES:
        return False
    if role in DIRECT_EDITABLE_ROLES or str(subrole_raw or "") in EDITABLE_SUBROLES:
        return True
    if _has_explicit_editable_flag(element) or _has_editable_dom_class(element):
        return True
    if _ax_is_settable(element, "AXValue"):
        return True
    return role != "AXWebArea" and _ax_is_settable(element, "AXSelectedText")


def _inspect_container_child(
    child: Any,
    depth: int,
    visited: list[Any],
    queue: deque[tuple[Any, int]],
) -> tuple[Any, Any]:
    """Inspect one child of a layout container; returns `(resolved_leaf_or_none, web_area_or_none)`."""
    c_role = str(_ax_get_attr(child, "AXRole")[1] or "")
    ok_cf, c_focused = _ax_get_attr(child, "AXFocused")
    if ok_cf and bool(c_focused):
        descended = _descend_shadow_or_inner_focused(child)
        d_role = str(_ax_get_attr(descended, "AXRole")[1] or "")
        if _is_directly_editable_node(descended) or (d_role and d_role not in COARSE_SHELL_ROLES):
            return descended, None
        if d_role in CONTAINER_TRAVERSAL_ROLES:
            visited.append(child)
            queue.appendleft((descended, depth + 1))
            return None, (child if c_role == "AXWebArea" else None)

    web_found = child if c_role == "AXWebArea" else None
    if c_role in CONTAINER_TRAVERSAL_ROLES:
        visited.append(child)
        if c_role == "AXWebArea":
            queue.appendleft((child, depth + 1))
        else:
            queue.append((child, depth + 1))
    return None, web_found


def _find_nested_focused_in_containers(roots: list[Any]) -> Any:
    """Tunnel through Electron `WebContentsView` / `BridgedContentView` / Tauri `WKWebView` containers
    to locate a nested `AXWebArea` or inner focused DOM control when `app_el` stops at the outer shell.
    """
    queue: deque[tuple[Any, int]] = deque()
    visited: list[Any] = []
    for root in roots:
        if root is not None and not _contains_ax_element(visited, root):
            visited.append(root)
            queue.append((root, 0))

    first_web_area: Any = None
    inspected = 0

    while queue and inspected < MAX_CONTAINER_BFS_NODES:
        node, depth = queue.popleft()
        inspected += 1
        if first_web_area is None and str(_ax_get_attr(node, "AXRole")[1] or "") == "AXWebArea":
            first_web_area = node

        ok_f, inner = _ax_get_attr(node, "AXFocusedUIElement")
        if ok_f and inner is not None and not _contains_ax_element(visited, inner):
            descended = _descend_shadow_or_inner_focused(inner)
            d_role = str(_ax_get_attr(descended, "AXRole")[1] or "")
            if _is_directly_editable_node(descended) or (d_role and d_role not in COARSE_SHELL_ROLES):
                return descended
            if d_role in CONTAINER_TRAVERSAL_ROLES and depth < MAX_CONTAINER_BFS_DEPTH:
                visited.append(descended)
                queue.appendleft((descended, depth + 1))

        if depth >= MAX_CONTAINER_BFS_DEPTH:
            continue

        ok_c, children = _ax_get_attr(node, "AXChildren")
        if not ok_c or not isinstance(children, (list, tuple)):
            continue

        for child in children[:24]:
            if child is None or _contains_ax_element(visited, child):
                continue
            leaf_hit, web_hit = _inspect_container_child(child, depth, visited, queue)
            if leaf_hit is not None:
                return leaf_hit
            if first_web_area is None and web_hit is not None:
                first_web_area = web_hit

    return first_web_area


def _resolve_focused_leaf(
    app_el: Any,
    win_el: Any,
    focused_el: Any,
    pid: int = 0,
) -> Any:
    """Resolve the deepest focused UI leaf across Shadow DOM, `AXSystemWide`, and multi-view containers."""
    leaf = _descend_shadow_or_inner_focused(focused_el)
    role = str(_ax_get_attr(leaf, "AXRole")[1] or "") if leaf is not None else ""

    if leaf is not None and (
        role not in COARSE_SHELL_ROLES or _is_directly_editable_node(leaf)
    ):
        return leaf

    sys_focused = _query_system_wide_focused(pid)
    if sys_focused is not None and not _ax_elements_equal(sys_focused, leaf):
        sys_leaf = _descend_shadow_or_inner_focused(sys_focused)
        sys_role = str(_ax_get_attr(sys_leaf, "AXRole")[1] or "")
        if _is_directly_editable_node(sys_leaf) or (
            sys_role and sys_role not in COARSE_SHELL_ROLES
        ):
            return sys_leaf

    nested = _find_nested_focused_in_containers([leaf, win_el])
    if nested is not None:
        return nested

    return leaf


def _evaluate_webarea_editability(target: Any) -> tuple[bool, str, Any]:
    """WebArea caret vs static read-only text selection refinement (FEAT-02)."""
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


def _has_disabled_ancestor(target: Any) -> bool:
    curr = target
    for _ in range(MAX_ANCESTOR_CLIMB):
        ok_p, parent = _ax_get_attr(curr, "AXParent")
        if not ok_p or parent is None or _ax_elements_equal(parent, curr):
            return False
        if _is_element_disabled(parent):
            return True
        p_role = str(_ax_get_attr(parent, "AXRole")[1] or "")
        if p_role in ("AXApplication", "AXWindow"):
            return False
        curr = parent
    return False


def _climb_editable_ancestors(target: Any) -> tuple[bool | None, str, Any]:
    """Climb up to 8 ancestor levels for rich-text `contenteditable` containers (Lexical/Notion/ProseMirror/Monaco)."""
    if _has_disabled_ancestor(target):
        return False, "disabled_ancestor", None

    for anc_attr in ("AXEditableAncestor", "AXHighestEditableAncestor"):
        ok_anc, editable_anc = _ax_get_attr(target, anc_attr)
        if ok_anc and editable_anc is not None and not _is_element_disabled(editable_anc):
            return True, "ax_editable_ancestor_attr", editable_anc

    curr = target
    for level in range(1, MAX_ANCESTOR_CLIMB + 1):
        ok_p, parent = _ax_get_attr(curr, "AXParent")
        if not ok_p or parent is None or _ax_elements_equal(parent, curr):
            break
        _, p_role_raw = _ax_get_attr(parent, "AXRole")
        p_role = str(p_role_raw or "")
        if p_role in ("AXApplication", "AXWindow"):
            break
        if (
            p_role in DIRECT_EDITABLE_ROLES
            or _has_explicit_editable_flag(parent)
            or _has_editable_dom_class(parent)
        ):
            return True, f"climbed_editable_ancestor_L{level}", parent
        if p_role != "AXWebArea" and (
            _ax_is_settable(parent, "AXValue") or _ax_is_settable(parent, "AXSelectedText")
        ):
            return True, f"climbed_settable_ancestor_L{level}", parent
        curr = parent

    return None, "", None


def _evaluate_editability(focused_el: Any, bundle_id: str) -> tuple[bool, str, Any]:
    """Determine (is_editable, reason, editable_anchor_element) for a focused AX element."""
    if focused_el is None:
        if bundle_id in TERMINAL_BUNDLE_IDS:
            return True, "terminal_bundle_allowlist", None
        if _is_custom_canvas_bundle(bundle_id):
            return True, "custom_canvas_app_allowlist", None
        return False, "no_focused_element", None

    target = _descend_shadow_or_inner_focused(focused_el)
    if _is_element_disabled(target):
        return False, "disabled_control", None

    _, role_raw = _ax_get_attr(target, "AXRole")
    _, subrole_raw = _ax_get_attr(target, "AXSubrole")
    role = str(role_raw or "")

    if role in NON_EDITABLE_CONTROL_ROLES:
        return False, f"non_editable_role:{role}", None

    if role in DIRECT_EDITABLE_ROLES or str(subrole_raw or "") in EDITABLE_SUBROLES:
        return True, f"direct_editable_role:{role}", target

    if _has_explicit_editable_flag(target) or _has_editable_dom_class(target):
        return True, "explicit_ax_editable", target

    if _ax_is_settable(target, "AXValue"):
        return True, "settable_ax_value", target

    if role == "AXWebArea":
        return _evaluate_webarea_editability(target)

    if _ax_is_settable(target, "AXSelectedText"):
        return True, "settable_ax_selected_text", target

    climbed_verdict, climbed_reason, climbed_anchor = _climb_editable_ancestors(target)
    if climbed_verdict is not None:
        return climbed_verdict, climbed_reason, climbed_anchor

    if bundle_id in TERMINAL_BUNDLE_IDS:
        return True, "terminal_bundle_allowlist", target

    if _is_custom_canvas_bundle(bundle_id) and role not in READONLY_DOCUMENT_OR_LIST_ROLES:
        return True, "custom_canvas_app_allowlist", target

    return False, f"non_editable_element:{role or 'unknown'}", None


def _is_empty_canvas_container(node: Any, depth: int = 0) -> bool:
    ok_c, children = _ax_get_attr(node, "AXChildren")
    if not ok_c or not children:
        return True
    if depth >= 2 or not isinstance(children, (list, tuple)) or len(children) > 4:
        return False
    for child in children:
        c_role = str(_ax_get_attr(child, "AXRole")[1] or "")
        if c_role not in EMPTY_CANVAS_VIEW_ROLES or not _is_empty_canvas_container(child, depth + 1):
            return False
    return True


def _is_window_chrome_child(
    child: Any,
    win_title: str,
    title_el: Any,
    proxy_el: Any,
) -> bool:
    c_role = str(_ax_get_attr(child, "AXRole")[1] or "")
    c_subrole = str(_ax_get_attr(child, "AXSubrole")[1] or "")
    if c_subrole in WINDOW_CHROME_SUBROLES or c_role == "AXGrowArea":
        return True
    if title_el is not None and _ax_elements_equal(child, title_el):
        return True
    if proxy_el is not None and _ax_elements_equal(child, proxy_el):
        return True
    if c_role == "AXStaticText" and win_title:
        val = str(_ax_get_attr(child, "AXValue")[1] or "")
        if val == win_title:
            return True
    return False


def _is_opaque_canvas_window(
    win_el: Any,
    resolved_leaf: Any,
    bundle_id: str,
) -> bool:
    """Detect GPU/OpenGL/Metal/SDL/GHOST immediate-mode windows (e.g. Blender, winit, SDL, GLFW)
    that expose only macOS `NSWindow` frame chrome and zero semantic content Accessibility tree.
    """
    if bundle_id in SYSTEM_NON_CANVAS_BUNDLE_IDS or win_el is None:
        return False
    win_role = str(_ax_get_attr(win_el, "AXRole")[1] or "")
    win_subrole = str(_ax_get_attr(win_el, "AXSubrole")[1] or "")
    if win_role != "AXWindow" or win_subrole in ("AXDesktop", "AXSystemFloatingWindow"):
        return False

    if resolved_leaf is not None:
        if _is_element_disabled(resolved_leaf):
            return False
        leaf_role = str(_ax_get_attr(resolved_leaf, "AXRole")[1] or "")
        if leaf_role not in ("", "AXWindow", "AXApplication", "AXUnknown", "AXGroup", "AXLayoutArea"):
            return False

    ok_c, children = _ax_get_attr(win_el, "AXChildren")
    if not ok_c or not isinstance(children, (list, tuple)):
        return False

    win_title = str(_ax_get_attr(win_el, "AXTitle")[1] or "")
    _, title_el = _ax_get_attr(win_el, "AXTitleUIElement")
    _, proxy_el = _ax_get_attr(win_el, "AXProxy")

    for child in children:
        if child is None or _is_window_chrome_child(child, win_title, title_el, proxy_el):
            continue
        c_role = str(_ax_get_attr(child, "AXRole")[1] or "")
        if c_role in EMPTY_CANVAS_VIEW_ROLES and _is_empty_canvas_container(child):
            continue
        return False
    return True


def _wake_chromium_ax_tree_and_poll(
    app_el: Any,
    poll_attempts: int = 10,
    sleep_sec: float = 0.025,
    *,
    win_el: Any = None,
    bundle_id: str = "",
    pid: int = 0,
) -> Any:
    """Wake lazy Chromium/Electron/Flutter/Qt renderer accessibility tree on cold start and poll until leaf mounts."""
    _ax_set_attr(app_el, "AXManualAccessibility", True)
    _ax_set_attr(app_el, "AXEnhancedUserInterface", True)
    for attempt in range(poll_attempts):
        time.sleep(sleep_sec)
        cur_win = win_el
        if cur_win is None:
            _, cur_win = _ax_get_attr(app_el, "AXFocusedWindow")
        ok_f, focused = _ax_get_attr(app_el, "AXFocusedUIElement")
        candidate = _resolve_focused_leaf(
            app_el,
            cur_win,
            focused if ok_f else None,
            pid=pid,
        )
        if candidate is None:
            continue
        _, role_raw = _ax_get_attr(candidate, "AXRole")
        role = str(role_raw or "")
        is_ed, _, _ = _evaluate_editability(candidate, bundle_id)
        if is_ed or role in NON_EDITABLE_CONTROL_ROLES:
            return candidate
        if role == "AXWebArea" and attempt >= 2:
            return candidate
        if role not in COARSE_SHELL_ROLES and role != "AXWebArea" and attempt >= 1:
            return candidate

    cur_win = win_el if win_el is not None else _ax_get_attr(app_el, "AXFocusedWindow")[1]
    ok_last, focused_last = _ax_get_attr(app_el, "AXFocusedUIElement")
    return _resolve_focused_leaf(
        app_el,
        cur_win,
        focused_last if ok_last else None,
        pid=pid,
    )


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


def _should_attempt_lazy_ax_wakeup(
    app_el: Any,
    resolved_leaf: Any,
    bundle_id: str,
    pid: int,
    initial_reason: str,
) -> bool:
    if initial_reason.startswith(("disabled_", "non_editable_role:")):
        return False
    ok_man, man_val = _ax_get_attr(app_el, "AXManualAccessibility")
    if ok_man and not bool(man_val):
        return True
    if not _is_lazy_ax_app(bundle_id, pid=pid, app_el=app_el):
        return False
    role = str(_ax_get_attr(resolved_leaf, "AXRole")[1] or "") if resolved_leaf is not None else ""
    return resolved_leaf is None or role in COARSE_SHELL_ROLES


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
    resolved_leaf = _resolve_focused_leaf(
        app_el,
        win_el,
        focused_el if ok_f else None,
        pid=pid,
    )
    editable, reason, anchor = _evaluate_editability(resolved_leaf, bundle_id)

    if not editable and _should_attempt_lazy_ax_wakeup(
        app_el, resolved_leaf, bundle_id, pid, reason
    ):
        resolved_leaf = _wake_chromium_ax_tree_and_poll(
            app_el,
            win_el=win_el,
            bundle_id=bundle_id,
            pid=pid,
        )
        if win_el is None:
            _, win_el = _ax_get_attr(app_el, "AXFocusedWindow")
        editable, reason, anchor = _evaluate_editability(resolved_leaf, bundle_id)

    if (
        not editable
        and not reason.startswith(("disabled_", "non_editable_role:", "readonly_webarea"))
        and not _is_chromium_or_electron_app(bundle_id, pid=pid, app_el=app_el)
        and _is_opaque_canvas_window(win_el, resolved_leaf, bundle_id)
    ):
        editable = True
        reason = "opaque_canvas_window"
        if resolved_leaf is None:
            resolved_leaf = win_el
        anchor = resolved_leaf

    role = str(_ax_get_attr(resolved_leaf, "AXRole")[1] or "") if resolved_leaf is not None else ""
    subrole = str(_ax_get_attr(resolved_leaf, "AXSubrole")[1] or "") if resolved_leaf is not None else ""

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
