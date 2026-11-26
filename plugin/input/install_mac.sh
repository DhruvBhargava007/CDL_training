#!/bin/bash
# Copies the steering-input plugin into ATS. Remove with: ./install_mac.sh --uninstall
set -euo pipefail
cd "$(dirname "$0")"
GAME="$HOME/Library/Application Support/Steam/steamapps/common/American Truck Simulator/American Truck Simulator.app/Contents/MacOS"
[ -x "$GAME/amtrucks" ] || { echo "ATS not found at $GAME"; exit 1; }
if pgrep -x amtrucks >/dev/null; then echo "Quit ATS first."; exit 1; fi
DST="$GAME/plugins/cdl_input.dylib"
if [ "${1:-}" = "--uninstall" ]; then rm -f "$DST"; echo "Removed $DST"; exit 0; fi
[ -f build/cdl_input.dylib ] || { echo "Build first: cmake -S . -B build && cmake --build build"; exit 1; }
mkdir -p "$GAME/plugins"
cp build/cdl_input.dylib "$DST"
echo "Installed $DST"
