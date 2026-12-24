#!/usr/bin/env bash
# One-time setup: create .venv, install pinned deps, run self-test.
set -e
cd "$(dirname "$0")"
echo "== Checking machine =="
python3 --version
if [ ! -x .venv/bin/python ]; then
  echo "== Creating virtualenv =="
  python3 -m venv .venv
fi
echo "== Installing pinned dependencies =="
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -r requirements.txt
echo "== Self-test =="
./run_sim --selftest
echo "Setup complete. Run: ./run_sim --duration 10"
echo "AprilTag eval (needs display/OpenGL): ./run_sim --duration 10 --evaluate"
