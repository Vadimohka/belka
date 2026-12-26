#!/usr/bin/env bash
set -euo pipefail
# Single-H200 dispatcher. No installation or training on --help/plan/check.
PACK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PACK_DIR"
usage() {
  cat <<'HELP'
Usage: bash ops/local/run_belka_h200_maxquality.sh COMMAND [options]
  plan     Resolve an immutable plan from prepared data; --model-tag is required.
  check    Verify a plan and optionally its measured hardware report.
  probe    Run real optimizer steps on one H200 or MIG. Requires training approval.
  execute  Train the verified plan; requires its passing H200 report.

Software only: bash owner.sh doctor
MIG synthetic inference only: bash owner.sh gpu-check --compile
Default profile: h200_mig_71gb (H200 MIG 4g.71gb). h200_max requires a full device.

Examples (after separate data preparation and training approval):
  ... plan --profile h200_mig_71gb --model-tag belka-h200-v1 --output .workspace/h200-ready/plan.json
  ... probe --plan .workspace/h200-ready/plan.json --output .workspace/h200-ready/hardware.json
  ... execute --plan .workspace/h200-ready/plan.json --hardware-report .workspace/h200-ready/hardware.json
  ... execute --plan .workspace/h200-ready/plan.json --hardware-report .workspace/h200-ready/hardware.json --resume

Planning options: --nanochat-dir, --base-dir, --python, --epochs or --base-iterations,
--sft-epochs or --sft-iterations, --budget-hours (default 168). See COMMAND --help.
For custom environments set NANOCHAT_DIR or BELKA_PYTHON for all commands.
The launcher never executes an interpreter selected by a JSON file.
CPU pipeline acceptance: plan --profile smoke, then execute --allow-cpu-smoke.
See docs/H200_TRAINING.md for preparation and transfer to the GPU server.
HELP
}
if [[ $# == 0 || "${1:-}" == -h || "${1:-}" == --help ]]; then usage; exit 0; fi
command="$1"; shift
case "$command" in plan|check|probe|execute) ;; *) usage >&2; exit 2 ;; esac
runtime="${NANOCHAT_DIR:-$PACK_DIR/.workspace/nanochat}"
if [[ -z "${NANOCHAT_DIR:-}" && -x "$PACK_DIR/.workspace/nanochat-h200/.venv/bin/python" ]]; then
  runtime="$PACK_DIR/.workspace/nanochat-h200"
fi
py="${BELKA_PYTHON:-}"
# Only explicit operator choices can override the interpreter during planning.
# For later checks the running Python is compared with the plan, never vice versa.
if [[ "$command" == plan ]]; then
  args=("$@")
  for ((i=0; i<${#args[@]}; i++)); do
    case "${args[i]}" in
      --nanochat-dir=*) runtime="${args[i]#*=}" ;;
      --python=*) py="${args[i]#*=}" ;;
      --nanochat-dir|--python)
        if ((i+1>=${#args[@]})) || [[ "${args[i+1]}" == --* ]]; then
          echo "ERROR: ${args[i]} requires a value" >&2; exit 2
        fi
        case "${args[i]}" in
          --nanochat-dir) runtime="${args[i+1]}" ;;
          --python) py="${args[i+1]}" ;;
        esac ;;
    esac
  done
fi
py="${py:-$runtime/.venv/bin/python}"
if [[ ! -x "$py" ]]; then
  echo "ERROR: Python environment missing: $py. Set BELKA_PYTHON or install the runtime with ops/local/install_nanochat_env.sh." >&2; exit 2
fi
if [[ "$command" == probe ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
  exec "$py" tools/h200_probe.py "$@"
fi
if [[ "$command" == execute ]]; then export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"; fi
if [[ "$command" == plan ]]; then
  exec "$py" tools/training_plan.py plan --nanochat-dir "$runtime" --python "$py" "$@"
fi
exec "$py" tools/training_plan.py "$command" "$@"
