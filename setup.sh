#!/usr/bin/env bash
# DeepGuard 2.0 setup for Linux and macOS.  Usage: ./setup.sh [--torch]
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 9), "Python 3.9+ is required"'
[ -d .venv ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt
if [ "${1:-}" = "--torch" ]; then python -m pip install -r requirements-torch.txt; fi
[ -f .env ] || cp .env.example .env
python -m deepguard2.download_weights
python -m deepguard2.check
echo
echo "Setup complete. Start the app with ./run.sh and open http://127.0.0.1:5000"
