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
if ((world <= 1 || prompts % dp)); then
    echo "Require train DP*TP > 1 and GLOBAL_PROMPTS divisible by train DP" >&2
    exit 2
fi
ep=${EP:-$((tp > 1 ? 4 : 1))}
[[ $ep =~ ^[1-9][0-9]*$ ]] || { echo "Expected positive EP" >&2; exit 2; }
edp=${EDP_SHARD:-$((ep > 1 ? world / ep : 1))}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 $((world - 1)))}
IFS=, read -ra devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
[[ ${#devices[@]} == "$world" ]] || { echo "Expected $world visible NPUs" >&2; exit 2; }
if [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
    set +u
    source /usr/local/Ascend/cann/set_env.sh || exit 1
    set -u
fi
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR ENABLE_DEEPSEEK_V4_BRIDGE
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo
export VLLM_ASCEND_ENABLE_NZ=0 VLLM_BATCH_INVARIANT=0 TASK_QUEUE_ENABLE=2 HCCL_DETERMINISTIC=true
export HCCL_IF_BASE_PORT=62600 HCCL_NPU_SOCKET_PORT_RANGE=62600-62799
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HYPER_RL_VLLM_LEADER_FIRST=1 V41_HCPRE=${V41_HCPRE:-torch}
[[ $V41_HCPRE == torch || $V41_HCPRE == native32 ]] || { echo "Invalid V41_HCPRE" >&2; exit 2; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mode=${MODE:-train}
config=examples/gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml
args=("$config" "--train.accelerator.dp_shard=$dp" "--train.accelerator.tp=$tp"
    "--train.accelerator.ep=$ep" "--train.accelerator.edp_shard=$edp"
    "--rollout.vllm.data_parallel_size=$rdp" "--rollout.vllm.tensor_parallel_size=$rtp"
    "--train.prompt_batch_size=$((prompts / dp))" "--train.response_mini_batch_size=$((prompts / dp * 4))"
    "--train.max_steps=$steps" --evaluation.enabled=false --logging.log_samples=0)
entry=scripts/train_rl.py
case $mode in
    train) ;;
    reload) entry=tests/st/_deepseek_v41_reload.py ;;
    reward_fixture)
        args+=(--agentic.module_path=tests.st._deepseek_v41_reward_fixture
               --agentic.environment=v41_reward_fixture --rollout.num_return_sequences=4
               --train.learning_gate.enabled=true --train.learning_gate.require_mixed_rewards=true)
        ;;
    *) echo "MODE must be train, reload or reward_fixture" >&2; exit 2 ;;
esac
hf=${HF_MODEL:-/models/DeepSeek-V41-tiny-4L-4E-hf}
rollout=${VLLM_MODEL:-/models/DeepSeek-V41-tiny-4L-4E-vllm}
data=${TRAIN_DATA:-/data/gsm8k/train.parquet}
logs=${LOG_DIR:-output/deepseek_v41}
mkdir -p "$logs"
logs=$(cd "$logs" && pwd -P)
# Keep compiler include paths stable across runs. Never reuse an interrupted run's files.
work="$logs/runtime"
(umask 077 && mkdir "$work") || { echo "Cannot create $work. Check active jobs or choose a new LOG_DIR." >&2; exit 1; }
trap 'rm -rf -- "$work"' EXIT
log="$logs/${mode}_t${dp}x${tp}_r${rdp}x${rtp}_$(date +%Y%m%d_%H%M%S)_$$.log"
args+=("--model.weights_path=$work/hf" "--model.tokenizer_path=$work/hf"
      "--rollout.vllm.model_path=$work/rollout" "--data.train_path=$data"
      "--train.checkpoint.output_dir=$logs/checkpoints" "--logging.wandb.directory=$logs/wandb")
{
    echo "[V41] $mode devices=$ASCEND_RT_VISIBLE_DEVICES train=$dp*$tp ep=$ep rollout=$rdp*$rtp hc_pre=$V41_HCPRE"
    echo "[V41] prompts=$prompts steps=$steps log=$log"
    if [[ $mode == reward_fixture ]]; then
        echo "[V41] TEST ONLY: synthetic rewards [0, 1, 2, 3] per prompt, independent of answer correctness"
    fi
    python examples/gsm8k/scripts/v41_runtime.py "$work" "$hf" "$rollout" "${args[@]}" || exit $?
    if [[ ${PREFLIGHT_ONLY:-0} == 1 ]]; then exit 0; fi
    export PYTHONPATH="$work:$PYTHONPATH"
    export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$logs/torch_extensions}
    python -m torch.distributed.run --nproc-per-node="$world" --master-port="${MASTER_PORT:-62599}" \
        "$entry" "${args[@]}" || exit $?
    echo "[V41] completed $mode"
} 2>&1 | grep --line-buffered -Fvx 'ninja: no work to do.' | tee "$log"
