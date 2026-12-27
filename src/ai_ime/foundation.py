"""L4 Pure Foundation: 0600 atomic config store, HTTP connection pool, release update checker, and text overlap algorithms.

Constitutional Layer: L4 (Pure Foundation — zero hardware, zero UI, zero upward imports).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import stat
import struct
import threading
from typing import Any, Callable, Literal
from urllib.parse import urlparse

import httpx

TriggerMode = Literal["hybrid", "hold", "toggle"]
FocusLockMode = Literal["lock_origin", "follow_current"]
HudStyle = Literal["light", "dark"]
HotkeyPreset = Literal[
    "right_option",
    "right_cmd",
    "fn",
    "option_space",
    "ctrl_space",
    "custom",
]

# Application configuration directory
DEFAULT_CONFIG_DIR = Path.home() / "Library" / "Application Support" / "AI-IME"
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_DIR / "config.json"

DEFAULT_ASR_BASE_URL = "http://127.0.0.1:8765/v1"
DEFAULT_LLM_BASE_URL = "http://127.0.0.1:9931/v1"
DEFAULT_UPDATE_FEED_URL = ""

# macOS Carbon HIToolbox virtual keycodes (intentionally omits Backspace / Delete)
KVK_RIGHT_COMMAND = 0x36  # 54
KVK_LEFT_COMMAND = 0x37   # 55
KVK_RIGHT_OPTION = 0x3D   # 61 (Default global trigger hotkey)
KVK_LEFT_OPTION = 0x3A    # 58
KVK_RIGHT_SHIFT = 0x3C    # 60
KVK_LEFT_SHIFT = 0x38     # 56
KVK_RIGHT_CONTROL = 0x3E  # 62
KVK_LEFT_CONTROL = 0x3B   # 59
KVK_FN = 0x3F             # 63
KVK_SPACE = 0x31          # 49
KVK_ESCAPE = 0x35         # 53
KVK_ANSI_V = 0x09         # 9  (Single Cmd+V paste keycode)

# CGEventFlags bitmasks
FLAG_SHIFT = 0x00020000
FLAG_CONTROL = 0x00040000
FLAG_OPTION = 0x00080000
FLAG_COMMAND = 0x00100000
FLAG_FN = 0x00800000

HOTKEY_PRESET_LABELS: dict[str, str] = {
    "right_option": "右 Option (⌥)",
    "right_cmd": "右 Command (⌘)",
    "fn": "Fn / 🌐 地球键",
    "option_space": "Option + Space (⌥ + 空格)",
    "ctrl_space": "Control + Space (⌃ + 空格)",
}

TRIGGER_MODE_LABELS: dict[str, str] = {
    "hybrid": "智能混合（轻按锁定免提 / 长按松手即停）",
    "hold": "按住说话（松开立即结束）",
    "toggle": "单击切换（按一下开始，再按一下结束）",
}

FOCUS_LOCK_LABELS: dict[str, str] = {
    "lock_origin": "锁定起始输入框（切窗口查资料后自动写回原处）",
    "follow_current": "跟随当前焦点（若切至只读页自动回退原输入框）",
}

HUD_STYLE_LABELS: dict[str, str] = {
    "light": "白色（温润白瓷）",
    "dark": "黑色（深空黑曜）",
}


def format_model_display_name(raw_model_id: str) -> str:
    """Format a server `/v1/models` ID cleanly for UI display (extracting model name if server returned a snapshot path)."""
    cleaned = (raw_model_id or "").strip()
    if not cleaned:
        return ""
    if cleaned.startswith(("/", "~")):
        skip_names = {"master", "main", "snapshots", "weights", "model"}
        parts = [p for p in Path(cleaned).parts if p and p != "/"]
        for seg in reversed(parts):
            low = seg.lower()
            if low in skip_names:
                continue
            if len(seg) >= 32 and all(c in "0123456789abcdefABCDEF" for c in seg):
                continue
            return seg.replace("--", "/")
    return cleaned


def encode_pcm16_wav_bytes(samples_float32: Any, sample_rate: int = 16000) -> bytes:
    """Encode normalized [-1.0, 1.0] mono float samples into a standard 44-byte RIFF PCM16 WAV byte buffer in RAM."""
    raw_bytes: bytes
    if hasattr(samples_float32, "clip") and hasattr(samples_float32, "astype"):
        clipped = samples_float32.reshape(-1).clip(-1.0, 1.0)
        pcm16 = (clipped * 32767.0).round().astype("<i2")
        raw_bytes = pcm16.tobytes()
    else:
        vals = [max(-1.0, min(1.0, float(v))) for v in samples_float32]
        raw_bytes = struct.pack(f"<{len(vals)}h", *(int(round(v * 32767.0)) for v in vals))

    data_size = len(raw_bytes)
    byte_rate = int(sample_rate) * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM integer format
        1,  # Mono channel
        int(sample_rate),
        byte_rate,
        2,  # Block align (1 ch * 2 bytes)
        16,  # Bits per sample
        b"data",
        data_size,
    )
    return header + raw_bytes


# ---------------------------------------------------------------------------
# 1. Endpoint URL Validator & Persistent HTTP Pool
# ---------------------------------------------------------------------------


class EndpointUrlError(ValueError):
    """Raised when an HTTP/HTTPS model endpoint URL is empty or uses an unsupported scheme."""


def normalize_http_endpoint_url(url: str) -> str:
    """Validate and normalize an HTTP/HTTPS model service endpoint URL."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise EndpointUrlError("服务地址不能为空。")

    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise EndpointUrlError("服务地址需以 http:// 或 https:// 开头。")

    host = (parsed.hostname or "").strip()
    if not host:
        raise EndpointUrlError("服务地址格式不正确。")

    return cleaned.rstrip("/")


class EndpointHttpPool:
    """Persistent HTTP connection pool for model service endpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._client: httpx.Client | None = None

    def get_client(self) -> httpx.Client:
        with self._lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(
                    trust_env=False,
                    limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
                    timeout=httpx.Timeout(connect=2.5, read=12.0, write=5.0, pool=2.0),
                )
            return self._client

    def post_json(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
        timeout_sec: float = 8.0,
    ) -> dict[str, Any]:
        safe_url = normalize_http_endpoint_url(url)
        client = self.get_client()
        resp = client.post(
            safe_url,
            json=payload,
            headers=headers,
            timeout=httpx.Timeout(connect=2.5, read=max(1.0, timeout_sec), write=5.0, pool=2.0),
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError("模型服务返回了非 JSON 对象响应。")
        return data

    def stream_post_sse_content(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
        cancel_event: threading.Event | None = None,
        stop_tag: str | None = None,
        idle_chunk_timeout_sec: float = 60.0,
    ) -> str:
        """Stream `/v1/chat/completions` via SSE with zero total-duration cap, instant closing-tag stop,
        and immediate socket abort when `cancel_event` is set (also transparently handles non-SSE JSON replies).
        """
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("cancelled_by_user")

        safe_url = normalize_http_endpoint_url(url)
        client = self.get_client()
        timeout = httpx.Timeout(
            connect=3.0,
            read=max(5.0, float(idle_chunk_timeout_sec)),
            write=10.0,
            pool=3.0,
        )
        with client.stream("POST", safe_url, json=payload, headers=headers, timeout=timeout) as resp:
            resp.raise_for_status()
            ctype = str(resp.headers.get("content-type", "") or "").lower()
            if "text/event-stream" not in ctype:
                raw_body = resp.read()
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("cancelled_by_user")
                data = json.loads(raw_body.decode("utf-8", errors="replace"))
                choices = data.get("choices") if isinstance(data, dict) else None
                if not isinstance(choices, list) or not choices:
                    raise ValueError("Empty choices in local LLM response")
                msg = choices[0].get("message") if isinstance(choices[0], dict) else None
                return str((msg or {}).get("content") or "")

            chunks: list[str] = []
            for line in resp.iter_lines():
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("cancelled_by_user")
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except Exception:
                    continue
                choices = evt.get("choices") if isinstance(evt, dict) else None
                if not isinstance(choices, list) or not choices:
                    continue
                first = choices[0] if isinstance(choices[0], dict) else {}
                delta = first.get("delta")
                piece = delta.get("content") if isinstance(delta, dict) else None
                if piece is None and isinstance(first.get("message"), dict):
                    piece = first["message"].get("content")
                if isinstance(piece, str) and piece:
                    chunks.append(piece)
                    if stop_tag and (
                        stop_tag in piece or stop_tag in "".join(chunks[-4:])
                    ):
                        break
            return "".join(chunks)

    def post_multipart_json(
        self,
        url: str,
        *,
        files: dict[str, tuple[str, bytes, str]],
        data: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        timeout_sec: float = 15.0,
    ) -> dict[str, Any]:
        safe_url = normalize_http_endpoint_url(url)
        client = self.get_client()
        resp = client.post(
            safe_url,
            files=files,
            data=data or {},
            headers=headers,
            timeout=httpx.Timeout(connect=2.0, read=max(2.0, timeout_sec), write=10.0, pool=2.0),
        )
        resp.raise_for_status()
        try:
            parsed = resp.json()
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        return {"text": resp.text}

    def get_json(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout_sec: float = 2.0,
    ) -> dict[str, Any]:
        safe_url = normalize_http_endpoint_url(url)
        client = self.get_client()
        resp = client.get(
            safe_url,
            headers=headers,
            timeout=httpx.Timeout(connect=1.5, read=max(0.5, timeout_sec), write=2.0, pool=1.0),
        )
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, dict) else {}

    def warm_async(self, base_url: str, api_key: str = "") -> None:
        """Silently warm up TCP/TLS connection on a daemon thread; never raises."""
        try:
            safe_base = normalize_http_endpoint_url(base_url)
        except EndpointUrlError:
            return

        def _probe() -> None:
            try:
                models_url = (
                    f"{safe_base}/models"
                    if safe_base.endswith("/v1")
                    else f"{safe_base}/v1/models"
                )
                safe_target = normalize_http_endpoint_url(models_url)
                headers = {"Authorization": f"Bearer {api_key.strip()}"} if api_key.strip() else None
                self.get_client().get(
                    safe_target,
                    headers=headers,
                    timeout=httpx.Timeout(connect=0.8, read=0.8, write=0.5, pool=0.5),
                )
            except Exception:
                return

        threading.Thread(target=_probe, name="ai-ime-http-warm", daemon=True).start()

    def close(self) -> None:
        with self._lock:
            if self._client is not None and not self._client.is_closed:
                self._client.close()
            self._client = None


SHARED_HTTP_POOL = EndpointHttpPool()


# ---------------------------------------------------------------------------
# 2. 0600 Atomic Configuration Store
# ---------------------------------------------------------------------------


@dataclass
class HotkeyConfig:
    """Global trigger shortcut configuration."""

    preset: HotkeyPreset = "right_option"
    custom_keycode: int = KVK_RIGHT_OPTION
    custom_modifiers: int = 0
    trigger_mode: TriggerMode = "hybrid"
    hold_threshold_ms: int = 280

    def display_label(self) -> str:
        return HOTKEY_PRESET_LABELS.get(self.preset, f"自定义键码 ({self.custom_keycode})")


@dataclass
class LocalEngineConfig:
    """Local HTTP ASR service + optional local HTTP LLM polish service configuration."""

    asr_base_url: str = DEFAULT_ASR_BASE_URL
    asr_model: str = ""
    asr_api_key: str = "local"
    hotwords: str = ""
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_model: str = ""
    llm_api_key: str = ""

    def is_asr_url_valid(self) -> bool:
        try:
            normalize_http_endpoint_url(self.asr_base_url)
            return True
        except EndpointUrlError:
            return False

    def has_llm_configured(self) -> bool:
        return bool(self.llm_base_url.strip())

    def is_llm_url_valid(self) -> bool:
        if not self.llm_base_url.strip():
            return True
        try:
            normalize_http_endpoint_url(self.llm_base_url)
            return True
        except EndpointUrlError:
            return False


@dataclass
class AppConfig:
    """Top-level application configuration."""

    require_editable_focus: bool = True
    focus_lock_mode: FocusLockMode = "lock_origin"
    play_sound_cues: bool = True
    hud_style: HudStyle = "light"
    hud_x: float | None = None
    hud_y: float | None = None
    clipboard_restore_delay_ms: int = 180
    enable_semantic_polish: bool = True
    custom_polish_prompt: str = ""
    update_feed_url: str = DEFAULT_UPDATE_FEED_URL
    auto_check_updates: bool = True
    skipped_update_version: str = ""
    hotkey: HotkeyConfig = field(default_factory=HotkeyConfig)
    local: LocalEngineConfig = field(default_factory=LocalEngineConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AppConfig:
        hotkey_raw = raw.get("hotkey") if isinstance(raw.get("hotkey"), dict) else {}
        local_raw = raw.get("local") if isinstance(raw.get("local"), dict) else {}

        hotkey = HotkeyConfig(
            **{
                k: v
                for k, v in hotkey_raw.items()
                if k in HotkeyConfig.__dataclass_fields__
            }
        )
        local = LocalEngineConfig(
            **{
                k: v
                for k, v in local_raw.items()
                if k in LocalEngineConfig.__dataclass_fields__
            }
        )

        scalar_keys = (
            "require_editable_focus",
            "focus_lock_mode",
            "play_sound_cues",
            "hud_style",
            "hud_x",
            "hud_y",
            "clipboard_restore_delay_ms",
            "enable_semantic_polish",
            "custom_polish_prompt",
            "update_feed_url",
            "auto_check_updates",
            "skipped_update_version",
        )
        kwargs: dict[str, Any] = {k: raw[k] for k in scalar_keys if k in raw}
        if kwargs.get("hud_style") not in ("light", "dark"):
            kwargs.pop("hud_style", None)
        return cls(hotkey=hotkey, local=local, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConfigStore:
    """Thread-safe JSON persistence with atomic temp-file swap and 0600 permissions."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or Path(
            os.environ.get("AI_IME_CONFIG_PATH", str(DEFAULT_CONFIG_PATH))
        )
        self._lock = threading.RLock()
        self._config: AppConfig = self.load()

    @property
    def config(self) -> AppConfig:
        with self._lock:
            return self._config

    def load(self) -> AppConfig:
        with self._lock:
            if not self.path.exists():
                self._config = AppConfig()
                return self._config
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self._config = AppConfig.from_dict(raw) if isinstance(raw, dict) else AppConfig()
            except Exception:
                self._config = AppConfig()
            return self._config

    def save(self, config: AppConfig | None = None) -> None:
        with self._lock:
            if config is not None:
                self._config = config
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(f".tmp.{os.getpid()}")
            tmp_path.write_text(
                json.dumps(self._config.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)
            tmp_path.replace(self.path)
            os.chmod(self.path, stat.S_IRUSR | stat.S_IWUSR)

    def update(self, mutator: Callable[[AppConfig], None]) -> AppConfig:
        with self._lock:
            mutator(self._config)
            self.save()
            return self._config


# ---------------------------------------------------------------------------
# 3. Deterministic Text Feature & Paragraph Chunking Algorithms
# ---------------------------------------------------------------------------

_LATIN_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_FILLER_CHARS = frozenset({"嗯", "啊", "呃", "哦", "唔", "呢", "吧", "呀", "嘛", "哈", "呐"})


def extract_semantic_tokens(text: str) -> list[str]:
    """Extract normalized CJK character tokens (excluding pure vocal fillers) and lowercase Latin words."""
    lowered = (text or "").lower()
    tokens: list[str] = []
    idx = 0
    length = len(lowered)
    while idx < length:
        ch = lowered[idx]
        if "\u4e00" <= ch <= "\u9fff":
            if ch not in _FILLER_CHARS:
                tokens.append(ch)
            idx += 1
        elif ch.isalnum() or ch == "_":
            match = _LATIN_WORD_RE.match(lowered, idx)
            if match:
                tokens.append(match.group(0))
                idx = match.end()
            else:
                idx += 1
        else:
            idx += 1
    return tokens


@dataclass(frozen=True)
class OverlapMetrics:
    """Deterministic unigram, unique-set, and bigram overlap scores between raw ASR speech and polished text."""

    unigram_recall: float
    unigram_precision: float
    bigram_recall: float
    source_token_count: int
    candidate_token_count: int
    unique_recall: float = 1.0
    bigram_precision: float = 1.0


def compute_overlap_metrics(source_text: str, candidate_text: str) -> OverlapMetrics:
    """Compute multiset unigram recall/precision, unique-token recall (deduplication-aware), and bigram scores."""
    src_tokens = extract_semantic_tokens(source_text)
    cand_tokens = extract_semantic_tokens(candidate_text)

    if not src_tokens:
        return OverlapMetrics(
            unigram_recall=1.0,
            unigram_precision=1.0 if not cand_tokens else 0.0,
            bigram_recall=1.0,
            source_token_count=0,
            candidate_token_count=len(cand_tokens),
            unique_recall=1.0,
            bigram_precision=1.0 if not cand_tokens else 0.0,
        )
    if not cand_tokens:
        return OverlapMetrics(
            unigram_recall=0.0,
            unigram_precision=0.0,
            bigram_recall=0.0,
            source_token_count=len(src_tokens),
            candidate_token_count=0,
            unique_recall=0.0,
            bigram_precision=0.0,
        )

    src_counts: dict[str, int] = {}
    for tok in src_tokens:
        src_counts[tok] = src_counts.get(tok, 0) + 1

    cand_counts: dict[str, int] = {}
    for tok in cand_tokens:
        cand_counts[tok] = cand_counts.get(tok, 0) + 1

    matched_unigrams = sum(min(cnt, cand_counts.get(tok, 0)) for tok, cnt in src_counts.items())
    uni_recall = matched_unigrams / len(src_tokens)
    uni_precision = matched_unigrams / len(cand_tokens)

    src_unique = set(src_counts)
    cand_unique = set(cand_counts)
    unique_rec = len(src_unique & cand_unique) / len(src_unique) if src_unique else 1.0

    if len(src_tokens) < 2:
        bi_recall = uni_recall
        bi_precision = uni_precision
    else:
        src_bigrams: dict[tuple[str, str], int] = {}
        for i in range(len(src_tokens) - 1):
            bg = (src_tokens[i], src_tokens[i + 1])
            src_bigrams[bg] = src_bigrams.get(bg, 0) + 1

        cand_bigrams: dict[tuple[str, str], int] = {}
        for i in range(len(cand_tokens) - 1):
            bg = (cand_tokens[i], cand_tokens[i + 1])
            cand_bigrams[bg] = cand_bigrams.get(bg, 0) + 1

        matched_bigrams = sum(
            min(cnt, cand_bigrams.get(bg, 0)) for bg, cnt in src_bigrams.items()
        )
        bi_recall = matched_bigrams / (len(src_tokens) - 1)
        bi_precision = (
            matched_bigrams / (len(cand_tokens) - 1) if len(cand_tokens) >= 2 else uni_precision
        )

    return OverlapMetrics(
        unigram_recall=uni_recall,
        unigram_precision=uni_precision,
        bigram_recall=bi_recall,
        source_token_count=len(src_tokens),
        candidate_token_count=len(cand_tokens),
        unique_recall=unique_rec,
        bigram_precision=bi_precision,
    )


def split_long_transcript_segments(text: str, max_chars: int = 1200) -> list[str]:
    """Split multi-minute transcripts (>max_chars) along natural sentence boundaries without losing text."""
    stripped = (text or "").strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    parts = re.split(r"(?<=[。！？!?；;\n])", stripped)
    chunks: list[str] = []
    current = ""
    for part in parts:
        if not part:
            continue
        if len(current) + len(part) <= max_chars:
            current += part
        else:
            if current:
                chunks.append(current.strip())
                current = ""
            if len(part) <= max_chars:
                current = part
            else:
                # Hard slice fallback if an unpunctuated ASR run exceeds max_chars
                for pos in range(0, len(part), max_chars):
                    sub = part[pos : pos + max_chars].strip()
                    if sub:
                        chunks.append(sub)
    if current.strip():
        chunks.append(current.strip())
    return chunks


# ---------------------------------------------------------------------------
# 4. Lightweight Static `latest.json` Release Version Checker (Scheme A)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UpdateCheckResult:
    """Result of checking a static `latest.json` release manifest (e.g. hosted on Cloudflare R2)."""

    has_update: bool
    current_version: str
    latest_version: str
    download_url: str
    notes: str
    pub_date: str = ""
    error: str = ""


def parse_semver_key(version_str: str) -> tuple[tuple[int, ...], int, str]:
    """Parse a SemVer string (`2.1.0`, `v2.1.0`, `2.1.0-beta.1`) into a comparable sort key.

    Stable releases sort strictly after pre-releases sharing the same numeric core (`is_stable == 1` > `0`).
    """
    cleaned = (version_str or "").strip()
    if cleaned.startswith(("v", "V")):
        cleaned = cleaned[1:].strip()
    cleaned = cleaned.split("+", 1)[0].strip()
    if "-" in cleaned:
        core_part, pre_part = cleaned.split("-", 1)
    else:
        core_part, pre_part = cleaned, ""

    nums: list[int] = []
    for seg in core_part.split("."):
        m = re.match(r"^\d+", seg.strip())
        nums.append(int(m.group(0)) if m else 0)
    while len(nums) > 1 and nums[-1] == 0:
        nums.pop()
    if not nums:
        nums = [0]
    is_stable = 0 if pre_part.strip() else 1
    return (tuple(nums), is_stable, pre_part.strip().lower())


def is_remote_version_newer(current_version: str, remote_version: str) -> bool:
    """Return True iff `remote_version` is strictly newer than `current_version`."""
    if not (remote_version or "").strip():
        return False
    return parse_semver_key(remote_version) > parse_semver_key(current_version)


def extract_release_manifest_fields(manifest: dict[str, Any]) -> tuple[str, str, str, str]:
    """Extract `(version, download_url, notes, pub_date)` from `latest.json` (supports flat & Tauri schemas)."""
    raw_ver = str(manifest.get("version") or manifest.get("tag_name") or "").strip()
    clean_ver = raw_ver[1:].strip() if raw_ver.startswith(("v", "V")) else raw_ver

    dl_url = str(
        manifest.get("download_url")
        or manifest.get("url")
        or manifest.get("homepage_url")
        or ""
    ).strip()
    if not dl_url and isinstance(manifest.get("platforms"), dict):
        platforms = manifest["platforms"]
        for key in ("darwin-aarch64", "macos-arm64", "darwin-universal", "darwin-x86_64"):
            plat = platforms.get(key)
            if isinstance(plat, dict) and str(plat.get("url") or "").strip():
                dl_url = str(plat["url"]).strip()
                break

    if dl_url:
        dl_url = normalize_http_endpoint_url(dl_url)

    notes = str(manifest.get("notes") or manifest.get("body") or "").strip()
    pub_date = str(manifest.get("pub_date") or manifest.get("published_at") or "").strip()
    return clean_ver, dl_url, notes, pub_date


def check_for_updates_from_feed(
    feed_url: str,
    current_version: str,
    *,
    http_pool: EndpointHttpPool | None = None,
    timeout_sec: float = 5.0,
) -> UpdateCheckResult:
    """Fetch static `latest.json` manifest over HTTP/HTTPS and check if a newer release DMG is available."""
    cur = (current_version or "").strip()
    try:
        safe_feed = normalize_http_endpoint_url(feed_url)
    except EndpointUrlError as exc:
        return UpdateCheckResult(
            has_update=False,
            current_version=cur,
            latest_version="",
            download_url="",
            notes="",
            error=str(exc),
        )

    pool = http_pool or SHARED_HTTP_POOL
    try:
        manifest = pool.get_json(safe_feed, timeout_sec=timeout_sec)
        if not manifest:
            return UpdateCheckResult(
                has_update=False,
                current_version=cur,
                latest_version="",
                download_url="",
                notes="",
                error="not_found",
            )
        latest_ver, dl_url, notes, pub_date = extract_release_manifest_fields(manifest)
        if not latest_ver:
            return UpdateCheckResult(
                has_update=False,
                current_version=cur,
                latest_version="",
                download_url="",
                notes="",
                error="not_found",
            )
        newer = is_remote_version_newer(cur, latest_ver)
        return UpdateCheckResult(
            has_update=newer,
            current_version=cur,
            latest_version=latest_ver,
            download_url=dl_url,
            notes=notes,
            pub_date=pub_date,
            error="",
        )
    except Exception as exc:
        resp_obj = getattr(exc, "response", None)
        status_code = getattr(resp_obj, "status_code", None)
        if status_code == 404:
            return UpdateCheckResult(
                has_update=False,
                current_version=cur,
                latest_version="",
                download_url="",
                notes="",
                error="not_found",
            )
        return UpdateCheckResult(
            has_update=False,
            current_version=cur,
            latest_version="",
            download_url="",
            notes="",
            error="network_unavailable",
        )
