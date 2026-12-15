#!/usr/bin/env bash
# Additional holdout on a different GPU, preserving the original samples.
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in
    rope)
        cd e1_rope
        mkdir -p results/replica
        python -u - <<'PY'
import argparse
import shutil
import experiment
import build

build.IR = experiment.RESULTS / "replica" / "artifacts"
experiment.RESULTS = build.IR.parent
shutil.copyfile(experiment.RESULTS.parent/"selection.json",experiment.RESULTS/"selection.json")
experiment.run(argparse.Namespace(seed=805,select=False))
PY
        ;;
    scratch)
        cd e2_scratch
        mkdir -p replica
        python -u - <<'PY'
import sys
import scratch
sys.argv=["scratch.py","906","60"]
scratch.ROOT = scratch.ROOT / "replica"
scratch.main()
PY
        ;;
    *) exit 2 ;;
esac
