#!/usr/bin/env bash
# Smoke demo: evaluate the released GRU-GRU-AFlow-GRU model on the first DEMO_SCANS scans of
# SemanticKITTI sequence 08 (validation split). The scans are fetched on first use into the
# mounted /workspace/Data/SemanticKitti by HTTP range requests from the public zips.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=/workspace/Data/SemanticKitti
N=${DEMO_SCANS:-40}
SEQ_DIR=$DATA/dataset/sequences/08
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "[demo] no GPU"; echo "[demo] RESULT: FAIL"; exit 1; }
if [ "$(find "$SEQ_DIR/velodyne" -name '*.bin' 2>/dev/null | wc -l)" -lt "$N" ]; then
    python docker/fetch_semantickitti_seq.py "$DATA" --seq 08 --first "$N"
fi
python docker/eval_valid.py --max-scans "$N"
