#!/usr/bin/env bash
# 담당자 검토 화면 실행. 브라우저에서 http://localhost:8501 을 연다 (Windows 브라우저에서도 열린다).
# 종료: Ctrl+C
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [ -x "$REPO_DIR/.venv/bin/streamlit" ]; then
  STREAMLIT="$REPO_DIR/.venv/bin/streamlit"
elif command -v streamlit >/dev/null 2>&1; then
  STREAMLIT="streamlit"
else
  echo "streamlit 이 없습니다. 먼저: source .venv/bin/activate && pip install -r requirements.txt" >&2
  exit 1
fi

echo "브라우저에서 http://localhost:8501 을 여세요. (종료: Ctrl+C)"
exec "$STREAMLIT" run app/review.py --server.headless true --browser.gatherUsageStats false --server.port 8501
