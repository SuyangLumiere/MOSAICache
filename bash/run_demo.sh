#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 scripts/verify_math_properties.py --backend auto --seed 17
python3 scripts/run_demo.py --preset m12_r3 --chunks 80 --seed 17 --backend auto
python3 scripts/infer_causal_forcing.py --duration-sec 60 --dry-run
