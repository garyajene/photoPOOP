#!/usr/bin/env bash
# Regenerate the stable and nightly app icons. Requires Python 3 and resvg.
set -euo pipefail
exec python3 "$(dirname "${BASH_SOURCE[0]}")/icons.py"
