#!/bin/bash
# Start the Harmony web app on this Mac (local trial). Open http://<this Mac's Wi-Fi address>:8765 on an iPhone on the
# same Wi-Fi. Settings by environment: HARMONY_ADAPTER (which trained 4B), HARMONY_N4B, HARMONY_APP_CAP, HARMONY_PORT.
cd "$(dirname "$0")"
export HF_HOME=~/BioSignalsData/harmony_rl/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
echo "On your iPhone: http://$(ipconfig getifaddr en0):${HARMONY_PORT:-8765}"
exec ~/BioSignalsData/harmony_rl/venv/bin/python -B server.py
