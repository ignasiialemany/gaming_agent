#!/usr/bin/env bash
# Restore the competition files into the repo root. Safe to run again: nothing
# already there is overwritten. Needs Kaggle credentials and accepted rules.
set -euo pipefail
cd "$(dirname "$0")/.."

ZIP=generalist-gaming-agent.zip
if [[ ! -d gga || ! -d assets || ! -d kit || ! -f games.json ]]; then
    [[ -f $ZIP ]] || uv run kaggle competitions download generalist-gaming-agent
    uv run python - "$ZIP" <<'PY'
import sys, zipfile
from pathlib import Path
with zipfile.ZipFile(sys.argv[1]) as z:
    z.extractall(members=[n for n in z.namelist() if not Path(n).exists()])
PY
fi

# Run the browser from the user's cache, not from the repo. Chromium's GPU process
# gives up root's right to ignore file permissions, so as root in another user's
# home it cannot load its own libraries: WebGL is silently off and Cavebots stays blank.
BROWSERS="${XDG_CACHE_HOME:-$HOME/.cache}/kaggle-gaming-agent/browsers"
mkdir -p "$BROWSERS"
cp -r kit/browsers/. "$BROWSERS/"
# The zip carries no execute bits, and the harness crashes (EACCES) without them.
chmod +x "$BROWSERS"/chromium-*/chrome-linux64/{chrome,chrome-wrapper,chrome_crashpad_handler} \
         "$BROWSERS"/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell \
         "$BROWSERS"/ffmpeg-*/ffmpeg-linux

# The listed paths are relative to assets/.
(cd assets && sha256sum --check --quiet ../assets.sha256)
echo "Competition files ready."
