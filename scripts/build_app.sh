#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

SIGN_ID="${CODESIGN_IDENTITY:--}"
OUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/dist}"
APP_BUNDLE="$OUT_DIR/AI语音输入法.app"

FORCE_REBUILD=0
for arg in "$@"; do
  if [[ "$arg" == "--force" || "$arg" == "-f" ]]; then
    FORCE_REBUILD=1
  fi
done

# When using ad-hoc signing ('-'), preserve an already-complete signed .app bundle unless --force is passed
# so iterative Python code tweaks never alter the Mach-O CDHash or invalidate macOS Accessibility TCC trust!
if [[ "$FORCE_REBUILD" -eq 0 && "$SIGN_ID" == "-" && -x "$APP_BUNDLE/Contents/MacOS/ai-ime-launcher" && -f "$APP_BUNDLE/Contents/Resources/AppIcon.icns" ]] && codesign --verify --deep --strict "$APP_BUNDLE" >/dev/null 2>&1; then
  echo "检测到完整已签名开发版应用包：$APP_BUNDLE"
  echo "（已保留现有 Mach-O 签名哈希以免辅助功能 TCC 授权失效；Python 源码修改重启即生效，如需强制重编启动壳请加 --force）"
  exit 0
fi

if [[ "$FORCE_REBUILD" -eq 1 && "$SIGN_ID" == "-" ]]; then
  # Clear stale historical ad-hoc CDHash records in macOS TCC so the fresh build registers cleanly
  tccutil reset Accessibility com.victor.ai-ime >/dev/null 2>&1 || true
fi

PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" -m ai_ime.menubar_host \
  --build-app \
  --output-dir "$OUT_DIR" \
  --sign-identity "$SIGN_ID" \
  --update-feed-url "${UPDATE_FEED_URL:-}"
