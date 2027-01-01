#!/usr/bin/env bash
# Explicitly reviewed tests. No trainer, tokenizer learning, model downloads or GPU probe.
set -euo pipefail
PACK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PACK_DIR"
export NANOCHAT_DIR="${NANOCHAT_DIR:-$PACK_DIR/.workspace/nanochat}"
py="${BELKA_PYTHON:-$NANOCHAT_DIR/.venv/bin/python}"
if [[ -z "${BELKA_PYTHON:-}" && ! -x "$py" && -x "$PACK_DIR/.venv/bin/python" ]]; then
  py="$PACK_DIR/.venv/bin/python"
fi
[[ -x "$py" ]] || { echo "Missing runtime Python: $py" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="" NANOCHAT_DTYPE=float32 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1 BELKA_REQUIRE_RUNTIME_TESTS=1
unset BELKA_API_KEY BELKA_AUDIT_ROOT BELKA_SDPA_BACKEND BELKA_CUDA_MEMORY_FRACTION
unset BELKA_CHECKPOINT_SLOT_BYTES BELKA_DISK_FLOOR_BYTES BELKA_TOKENIZER_THREADS BELKA_TOKENIZER_BATCH
if [[ "$(uname -s)" == Darwin ]]; then export GLOO_SOCKET_IFNAME=lo0; else export GLOO_SOCKET_IFNAME=lo; fi
"$py" ops/local/patch_nanochat_runtime.py --nanochat-dir "$NANOCHAT_DIR" --verify-only >/dev/null
# Keep the trainer integration tests and BPE fitting fixtures out of this list.
tests=(
  attention_backend_identity attention_device_routing base_resume_config batched_decode
  belka_disable_generic_eval bpb_validation bpb_collective chat_web_health chat_web_launcher
  checkpoint_collective_load checkpoint_discovery checkpoint_manifest_schema checkpoint_metadata
  checkpoint_recovery checkpoint_rng_restore checkpoint_save_preflight generation_replay
  h200_admission h200_resources h200_plan_evidence h200_policy inference_benchmark loader_topology_preflight
  local_entrypoint_roots offline_runtime owner_entrypoint_static parquet_cursor_resume
  parquet_rank_stride patchers pipeline_audit_regressions runtime_contracts_v2 sampling_controls
  sequence_packer_blocks sequence_packer_resume smoke_scripts_static training_entrypoint_repairs
  training_horizon web_contracts_v2 web_sessions web_ui_stream
)
files=()
for name in "${tests[@]}"; do files+=("tests/test_$name.py"); done
exec "$py" -m pytest -q -rs --tb=short -p no:cacheprovider "${files[@]}" \
  tests/test_training_plan.py::test_budget_rejects_invalid_horizon \
  tests/test_training_plan.py::test_sft_budget_does_not_reuse_large_pretraining_batch \
  tests/test_h200_probe_contract.py::test_probe_uses_current_trainer_lr_scaling_and_sft_inheritance \
  -k 'not test_masked_microbatch_gradient'
