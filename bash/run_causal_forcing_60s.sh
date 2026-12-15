#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
args=(--duration-sec 60)
if [[ -n "${CAUSAL_FORCING_ROOT:-}" ]]; then
  args+=(--causal-forcing-root "${CAUSAL_FORCING_ROOT}")
fi
if [[ -n "${CHECKPOINT:-}" ]]; then
  args+=(--checkpoint "${CHECKPOINT}")
fi
if [[ -n "${PROMPT:-}" ]]; then
  args+=(--prompt "${PROMPT}")
fi
if [[ -n "${SEED:-}" ]]; then
  args+=(--seed "${SEED}")
fi
python3 scripts/infer_causal_forcing.py "${args[@]}" "$@"
