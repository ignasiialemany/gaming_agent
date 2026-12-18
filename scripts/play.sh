#!/usr/bin/env bash
# Play games locally with the bundled browser. Arguments go to gga.runner, e.g.
#   scripts/play.sh --game off_line --agent submission/agent.py --minutes 1
set -euo pipefail
cd "$(dirname "$0")/.."
export GGA_HEADLESS="${GGA_HEADLESS:-1}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-${XDG_CACHE_HOME:-$HOME/.cache}/kaggle-gaming-agent/browsers}"
exec uv run python -m gga.runner "$@"
