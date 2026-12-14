#!/bin/sh
# Linux/macOS: run viewer and ML sender together. Ctrl+C stops both.
cd "$(dirname "$0")"
EXE=bin/Debug/HeartSimulator; [ -x "$EXE" ] || EXE=bin/Release/HeartSimulator
[ -x "$EXE" ] || { echo "Build the viewer first."; exit 1; }
"$EXE" &
VIEW=$!
sleep 2
trap 'kill $VIEW 2>/dev/null' EXIT INT TERM
python3 cora_ml_sender.py
