#!/usr/bin/env bash
# Single-node synchronous GRPO. Arguments are train DP, train TP, rollout DP, rollout TP.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $# != 4 ]]; then
    echo "Usage: bash $0 TRAIN_DP TRAIN_TP ROLLOUT_DP ROLLOUT_TP" >&2
    exit 2
fi
dp=$1 tp=$2 rdp=$3 rtp=$4
prompts=${GLOBAL_PROMPTS:-8}
steps=${STEPS:-3}
for n in "$@" "$prompts" "$steps"; do
    [[ $n =~ ^[1-9][0-9]*$ ]] || { echo "Expected positive integer, got $n" >&2; exit 2; }
done
world=$((dp * tp))
if ((world <= 1 || world != rdp * rtp || prompts % dp)); then
    echo "Require train DP*TP = rollout DP*TP > 1 and GLOBAL_PROMPTS divisible by train DP" >&2
    exit 2
fi
ep=${EP:-$((tp > 1 ? 4 : 1))}
[[ $ep =~ ^[1-9][0-9]*$ ]] && ((world % ep == 0)) || { echo "EP must divide world size" >&2; exit 2; }
edp=${EDP_SHARD:-$((ep > 1 ? world / ep : 1))}
[[ $edp =~ ^[1-9][0-9]*$ ]] && ((world % (ep * edp) == 0)) || { echo "Invalid EDP_SHARD" >&2; exit 2; }
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 $((world - 1)))}
IFS=, read -ra devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
[[ ${#devices[@]} == "$world" ]] || { echo "Expected $world visible NPUs" >&2; exit 2; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
mode=${MODE:-train}
case $mode in
    train) entry=scripts/train_rl.py ;;
    reload) entry=tests/st/_deepseek_v41_reload.py ;;
    *) echo "MODE must be train or reload" >&2; exit 2 ;;
esac
config=examples/gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml
args=("$config" "--train.accelerator.dp_shard=$dp" "--train.accelerator.tp=$tp"
    "--train.accelerator.ep=$ep" "--train.accelerator.edp_shard=$edp"
    "--rollout.vllm.data_parallel_size=$rdp" "--rollout.vllm.tensor_parallel_size=$rtp"
    "--train.prompt_batch_size=$((prompts / dp))" "--train.response_mini_batch_size=$((prompts / dp * 4))"
    "--train.max_steps=$steps" --evaluation.enabled=false --logging.log_samples=0)
if [[ -n ${HF_MODEL:-} ]]; then
    args+=("--model.weights_path=$HF_MODEL" "--model.tokenizer_path=$HF_MODEL")
fi
if [[ -n ${VLLM_MODEL:-} ]]; then args+=("--rollout.vllm.model_path=$VLLM_MODEL"); fi
if [[ -n ${TRAIN_DATA:-} ]]; then args+=("--data.train_path=$TRAIN_DATA"); fi
logs=${LOG_DIR:-output/deepseek_v41}
mkdir -p "$logs"
log="$logs/${mode}_t${dp}x${tp}_r${rdp}x${rtp}_$(date +%Y%m%d_%H%M%S)_$$.log"
{
    echo "[V41] mode=$mode devices=$ASCEND_RT_VISIBLE_DEVICES train=$dp*$tp ep=$ep edp=$edp rollout=$rdp*$rtp"
    echo "[V41] global_prompts=$prompts steps=$steps log=$log"
    python - "${args[@]}" <<'PY' || exit $?
import sys
from hyper_rl.config.loader import load_config
from hyper_rl.config.deepseek_v41 import validate_v41_parallel
config = load_config(sys.argv[1], sys.argv[2:])
validate_v41_parallel(config, config["model"]["weights_path"])
print("[V41] model preflight passed")
PY
    if [[ ${PREFLIGHT_ONLY:-0} == 1 ]]; then exit 0; fi
    python -m torch.distributed.run --nproc-per-node="$world" --master-port="${MASTER_PORT:-29500}" "$entry" "${args[@]}" || exit $?
    echo "[V41] completed $mode"
} 2>&1 | tee "$log"
