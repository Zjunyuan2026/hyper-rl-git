# GSM8K 训练示例

[English](README.md) | **简体中文**

这里提供完整模型在 GSM8K 上的 native 与 unified 训练对照，比较 reward、耗时和吞吐。验证算子或并行改动后逐 token 的 log-prob 是否一致，请使用[两步数值验收](../consistency/README.md)。

<a id="deepseek-v4-1-parallel"></a>

## DeepSeek V4.1 减层模型单机八卡同步训推

本节使用 4 层、4 个路由专家的模型（4L4E）运行 GSM8K。推理先生成样本，训练再更新策略并同步权重，两端轮流使用同一组 8 张 NPU。**训练 TP 可选 1、2、4、8，推理 TP 只选 1、2。**

### 第一次运行

此示例面向 Ascend A3、Python 3.12、CANN 9.2.1、vLLM 和 vLLM-Ascend 0.30.0。
镜像需包含 [项目锁定的 Hyper-Parallel wheel](../../pyproject.toml) 与训练依赖。
在容器内进入仓库根目录，将下面的路径改为容器内的实际挂载路径。两份模型应来自同一检查点，分别使用 Hugging Face 训练格式和 vLLM 推理格式。模型与数据可只读挂载，日志目录需可写并支持符号链接。

```bash
export HF_MODEL=/models/DeepSeek-V41-tiny-4L-4E-hf
export VLLM_MODEL=/models/DeepSeek-V41-tiny-4L-4E-vllm
export TRAIN_DATA=/data/gsm8k/train.parquet
export LOG_DIR=/output/deepseek_v41
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
RUN=examples/gsm8k/scripts/run_deepseek_v41_parallel.sh

# 预检模型、数据路径和并行配置。预检通过后，启动 3 步训练。
PREFLIGHT_ONLY=1 bash "$RUN" 4 2 4 2 && STEPS=3 bash "$RUN" 4 2 4 2
```

### 如何设置 DP 和 TP

[启动脚本](scripts/run_deepseek_v41_parallel.sh) 的四个位置参数固定为 **训练 DP、训练 TP、推理 DP、推理 TP**。
DP（数据并行）决定有几组设备处理不同样本，TP（张量并行）决定每组用几张卡共同计算。
例如 `4 2 4 2` 表示训练和推理各自都分成 4 组，每组 2 卡。

八卡时先分别选择两端的 TP，再用 `DP = 8 / TP` 算出各自的 DP。下表每个单元格都给出了完整的四个参数。

| 训练 DP | 训练 TP | 默认训练 EP | 推理 DP8、TP1 | 推理 DP4、TP2 |
| ---: | ---: | ---: | :--- | :--- |
| 8 | 1 | 1 | `8 1 8 1` | `8 1 4 2` |
| 4 | 2 | 4 | `4 2 8 1` | `4 2 4 2` |
| 2 | 4 | 4 | `2 4 8 1` | `2 4 4 2` |
| 1 | 8 | 4 | `1 8 8 1` | `1 8 4 2` |

在上面的终端中，等上一项任务结束后，任选一条运行。无需修改 [YAML 配置](configs/deepseek_v41_tiny_gsm8k_8npu.yaml)。

```bash
# 训推并行相同，均为 DP4、TP2
STEPS=3 bash "$RUN" 4 2 4 2

# 训推并行不同，训练 DP2、TP4，推理 DP4、TP2
STEPS=3 bash "$RUN" 2 4 4 2
```

- **推理 TP 限制**。当前模型只有 2 个 Engram 头，现有推理分片方式要求头数能被 TP 整除。因此 `2 4 4 2` 可用，反过来的 `4 2 2 4` 会在预检时失败。
- **专家并行 EP**。启动脚本按训练 TP 自动选择表中的 EP。EP 使用同一组设备，不再乘入总卡数。训练 TP 大于 1 时需要 EP 大于 1，且 EP 必须整除 4 个路由专家。
- **批量大小**。`GLOBAL_PROMPTS` 默认是 8，必须能被训练 DP 整除。例如训练 DP2 时，每组分到 4 条提示。比较不同拓扑时建议保持全局提示数不变。

### 如何确认运行成功

预检成功会打印 `[DeepSeek V4.1] model and runtime preflight passed`。预检不会启动分布式训练。
正式训练完成后应看到 `[DeepSeek V4.1] completed train`。启动时会打印本次日志路径，下面的命令可查看最近一次训练的关键指标。

```bash
log=$(ls -t "$LOG_DIR"/train_*.log | head -n 1)
grep -E 'rollout_log_probs_diff_mean|Failed to load weights|Traceback|\[DeepSeek V4\.1\] completed' "$log"
```

检查每一步的 `training/log_probs_valid_tokens` 是否大于 0，以及 `training/rollout_log_probs_diff_mean` 是否为有限值。
后者是同一批有效生成 token 上训练与推理 LogP 的平均绝对误差（MAE）。若出现 NaN 或权重加载警告，请保留完整日志排查。

如需单独检查权重同步，可在训练结束后运行以下命令。该模式保持策略不变，检查重新发布前后贪心生成的 token 是否一致，以及 LogP 的最大绝对误差是否在默认容差 0.01 内。此容差只用于重载检查。

```bash
MODE=reload bash "$RUN" 4 2 4 2
```

### 用人工奖励验证非零 Advantage（仅测试）

若减层模型的回答全部得零分，可在同一终端中单独运行以下测试。请勿将该模式用于正式训练或评估解题能力。

```bash
MODE=reward_fixture STEPS=3 bash "$RUN" 4 2 4 2
```

每个提示仍由 vLLM 生成 4 条回答。[测试环境](../../tests/st/_deepseek_v41_reward_fixture.py) 按提示内的采样编号 0、1、2、3 分配同值奖励，与回答返回顺序无关。GRPO 使用人工奖励计算优势，`reward/accuracy` 仍记录真实答题正确率。
默认 `MODE=train` 使用原始 GSM8K 奖励。

脚本启用训练框架的学习检查，要求全局奖励有差异、梯度范数大于零、策略版本与步数一致。
查看 `$LOG_DIR/reward_fixture_*.log`，确认每步 `reward/mean=1.5`、`reward/zero_std_groups=0`、
`train/advantage_min < 0 < train/advantage_max`，且 `train/gradient_norm` 有限并大于零。
组内优势中心化后，平均策略损失可能接近零。运行完成会打印 `[DeepSeek V4.1] completed reward_fixture`。
不同运行会重新采样，严格比较不同并行配置的梯度时还需固定输入和生成序列。

### 更换模型规模和镜像

上表只适用于当前 4L4E 模型。更换模型时，把 `HF_MODEL` 和 `VLLM_MODEL` 指向同一策略的两份权重目录，
先执行 `PREFLIGHT_ONLY=1 bash "$RUN" 4 2 4 2`。检查日志里的层数、专家数、EP 和运行模式。
预检通过仅表示配置和文件准备成功。全量模型的显存需求、算子支持和训练精度仍需在目标硬件验证。

- 训练 TP 为 1 时默认 EP 为 1，否则取总卡数与路由专家数的最大公约数。可用 `EP` 和 `EDP_SHARD` 覆盖。
  当前训练方案要求 TP 大于 1 时 EP 也大于 1。词表大小能被 TP 整除时，启动器让 Hyper-Parallel 规划词嵌入和输出层的切分。
- 推理启用 Engram 时，哈希列数为 `engram_n_heads × (engram_max_ngram_size - 1)`。
  DP 组共享表时列数须能被推理 TP 整除。还要满足注意力头数和分组等约束。
- 训练配置中的 `v41_model_mode=validation_crop` 默认使用 `compat`，保留旧 A3 镜像的 HcPre、路由、加载和退出适配。
  只有镜像已修复 HcPre premix 时才可在兼容模式下使用 `DEEPSEEK_V41_HCPRE=native32`。
- `v41_model_mode=full` 或未声明该字段时默认使用 `native`，直接使用镜像内的 vLLM 和 vLLM-Ascend。
  已修复的镜像也可用 `DEEPSEEK_V41_RUNTIME=native` 对减层模型关闭兼容补丁。若旧减层模型缺少模式字段，需先核对导出配置，
  切换 `DEEPSEEK_V41_RUNTIME` 不会改变模型的 Engram 布局。

Engram 资源优先取 `ENGRAM_ASSETS`，其次取训练目录中的 `engram_assets.json`。缺省时由 Hyper-Parallel
从推理目录的嵌套 `text_config` 重建，减层模型沿用导出的桶大小和对齐参数，全量模型使用 `released=True`。
脚本在 `LOG_DIR/runtime` 生成临时配置并链接权重，仅 `compat` 会复制并修改 4 个镜像 Python 文件。
正常退出后只保留日志和编译缓存。同一日志目录一次只运行一个任务。

## 50 步训练配方

| 模型 | Native | Unified | 运行入口 |
| --- | --- | --- | --- |
| Qwen3-4B · 8 NPU | [配置](configs/qwen3_4b_gsm8k_native_50step.yaml) | [配置](configs/qwen3_4b_gsm8k_unified_50step.yaml) | [宿主机 Docker 启动器](scripts/run_qwen3_4b_8npu.sh) · [运行命令](#启动八卡实验) |
| Qwen3-30B-A3B · 16 NPU | [配置](configs/qwen3_30b_a3b_gsm8k_native_16npu.yaml) | [配置](configs/qwen3_30b_a3b_gsm8k_unified_16npu.yaml) | [容器内启动器](scripts/run_qwen3_moe_16npu.sh) · [运行命令](#启动十六卡实验) |

两组实验共用[数据划分](#划分-gsm8k-数据集)和[文件校验](#校验训练集和验证集)流程。训练与验证结果见 [50 步结果](#50-步结果)。

## 其他训练配方

| 任务 | 配置 |
| --- | --- |
| Qwen3-4B，使用 Codex | [Codex GRPO](configs/qwen3_4b_gsm8k_codex_50step.yaml) |
| GSPO，使用内部 runner | [GSPO](configs/qwen3_4b_gsm8k_gspo.yaml) |
| PPO，使用 Critic 与内部 runner | [PPO](configs/qwen3_4b_gsm8k_ppo.yaml) |
| 模型奖励，使用内部 runner | [Reward Model](configs/qwen3_4b_gsm8k_model_reward.yaml) |
| DeepSeek Harness | [DeepSeek Harness](configs/deepseek_multi_turn.yaml) |
| Qwen3-30B-A3B，使用内部 runner | [MoE GRPO](configs/qwen3_30b_a3b_gsm8k_vllm.yaml) |
| Qwen3-30B-A3B，使用 Codex | [MoE Codex](configs/qwen3_30b_a3b_codex_multi_turn.yaml) |

按算法和 agent runner 选择配方，再通过 CLI 覆盖部署相关路径。
Codex 配方保留已有的 50-step 文件名；实际运行步数由 `--train.max_steps` 选择。
路由重放见 [MoE 指南](../../docs/moe_code_agent.zh.md)，
外部 runner 见 [Agentic RL 指南](../../docs/agentic_rl.zh.md)。

## 运行训练

从仓库根目录启动。每步使用 128 道题，每题采样 8 个回答，生成上限为 1,024 token。训练温度为 1，验证在固定的 500 题上贪心生成。

### 划分 GSM8K 数据集

输入目录需要包含 RL 格式的 `train.parquet` 和 `test.parquet`，两者均含 `prompt` 和 `extra_info` 列。从原始训练集和测试集分别抽样：

| 原始文件 | 抽样 | 用途 |
| --- | --- | --- |
| `train.parquet` | 从 7,473 题中抽 6,400 题 | 每步 128 题，50 步使用全部 6,400 题 |
| `test.parquet` | 从 1,319 题中抽 500 题 | 每次验证都使用这 500 题 |

[数据准备脚本](scripts/prepare_50step_data.py)对两个文件分别初始化 `random.Random(42)`，无放回抽样，按抽取顺序写出。训练配置设置了 `data.shuffle: false`。先在仓库根目录设置示例和切分目录：

~~~bash
example=examples/gsm8k
export GSM8K_DATA=/absolute/path/to/gsm8k-6400-500
~~~

已有切分文件时直接进入校验。首次准备数据时执行：

~~~bash
source_data=/absolute/path/to/full-rl-format-gsm8k
mkdir -p "$GSM8K_DATA"
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD/$example/scripts:/scripts:ro" -v "$source_data:/source:ro" \
  -v "$GSM8K_DATA:/prepared" --entrypoint python \
  swr.cn-east-3.myhuaweicloud.com/huawei-hyper-rl/hyper-rl:v0.23.0.post1-code-agent-arm64 \
  /scripts/prepare_50step_data.py /source /prepared
~~~

### 校验训练集和验证集

在宿主机执行以下命令。两个文件都显示 `OK` 即可按相同题目和顺序复现实验。

~~~bash
(cd "$GSM8K_DATA" && sha256sum -c - <<'SHA256'
c6042460fb5167bee9f972177c643ecb7f25c33333d77b852415d04cc0239670  train.parquet
29e894be64353f5d4b2caa445be5b9e33d4e1dfd5c73a0bd337db247013ee29a  test.parquet
SHA256
)
~~~

### 启动八卡实验

完整 Qwen3-4B 采用训练 FSDP8/TP1、rollout DP4 × TP2。两份配方均由 Actor 重算旧策略 log-prob，使用图执行、前缀缓存和 chunked prefill；unified 还启用 Level 3、PIK 和 V4 Attention。

在可用的八张 NPU 上依次执行。每组使用独立的新结果目录，每 5 步保存一次。按本次约 53 GiB/份的记录，每组为十份 checkpoint 预留约 540 GiB 及日志空间。启动脚本选择对应镜像并安装挂载仓库的 RL 运行时。unified 需要修补版 V4 wheel，可用仓库的[构建脚本](../../docker/build_v4_wheel.sh)生成。[镜像说明](../../docker/README.zh.md)

~~~bash
export GSM8K_MODEL=/absolute/path/to/Qwen3-4B
runs=/absolute/path/to/results
GSM8K_RESULTS="$runs/native" "$example/scripts/run_qwen3_4b_8npu.sh" native

export V4_WHEEL=/absolute/path/to/flash_attn_npu-0.5.0+hpbi1-cp312-cp312-linux_aarch64.whl
GSM8K_RESULTS="$runs/unified" "$example/scripts/run_qwen3_4b_8npu.sh" unified
~~~

离线运行时可设置 `EXTRA_WHEELS`，指向包含 `peft==0.21.2` 和 `accelerate==1.12.0` 两个 wheel 的目录。日志写入 `$GSM8K_RESULTS/train.log`，实际解析配置位于 `checkpoints/effective_config.json`。冒烟检查可在命令末尾加 `--train.max_steps=3`。

### 启动十六卡实验

在已安装 Hyper-RL、vLLM-Ascend 0.30 及所需算子的容器内，从仓库根目录依次运行。完整 Qwen3-30B-A3B 使用训练 FSDP8/TP2/EP8，rollout DP8/TP2/EP16。两份配方均启用 decode 全图，每个 engine 最大并发 128。启动器在 `GSM8K_RESULTS` 下为每次运行创建单独目录。

~~~bash
export GSM8K_MODEL=/models/Qwen3-30B-A3B
export GSM8K_DATA=/data/gsm8k-6400-500
export GSM8K_RESULTS=/results
runner=examples/gsm8k/scripts/run_qwen3_moe_16npu.sh
bash "$runner" native 50
bash "$runner" unified 50
~~~

短跑可将 `50` 改为 `2`。Native 默认关闭 R3；给 native 命令追加 `--train.router_replay.mode=R3` 即可验证路由回放。每次训练的 `train.log` 都记录 Actor 与 rollout 的采样 token 概率差，运行信息和设备采样分别写入 `run-info.txt` 和 `resources.log`。

## 50 步结果

### Qwen3-4B

两组均在八张 NPU 上完成了 50 步单轮 GRPO 训练，使用规则奖励，并在相同的 500 道题上贪心评估。Native 使用 vLLM 0.23，Unified 使用 vLLM 0.30。

| 指标 | Native | Unified |
| --- | ---: | ---: |
| 初始验证答对 | 179/500（35.8%） | 195/500（39.0%） |
| 第 50 步验证答对 | 472/500（94.4%） | 465/500（93.0%） |
| 第 41–50 步平均训练秒/步 | 89.08 | 116.61 |
| 第 41–50 步 rollout 输出 tokens/s | 12,219 | 11,184 |

训练步计时包含 rollout、训练和权重发布，评估与 checkpoint 另外计时。输出吞吐按区间总输出 token 数除以总生成时间计算。unified 第 5、25 步的独立复核分别覆盖 380,967、211,810 个响应 token，两次全词表 logits 最大绝对差均为 0。对同一份 unified step 50 权重独立冷启动复评三次，均为 465/500，均值 93.0%，样本标准差为 0，500 题的回答文本与逐题 reward 均一致。该复评衡量固定权重的评估重复性。两条训练曲线各来自一次独立训练。

![Qwen3-4B 在 GSM8K 上的训练和验证 reward](images/qwen3_4b_gsm8k_reward.png)

### Qwen3-30B-A3B

第 50 步，native 和 unified 均答对 468/500（93.6%）。两组每个训练步均有有效的概率对照，unified 在全部 50 步的采样 token 最大绝对 log-prob 差均为 0。50 步平均训练耗时分别为 248.25 秒/步和 371.61 秒/步。

![Qwen3-30B-A3B 在 GSM8K 上的 50 步训练 reward 和验证准确率](images/qwen3_30b_a3b_gsm8k_reward.png)

## 奖励与 Agent 交互

规则奖励由 `agent.py::compute_gsm8k_reward()` 实现。
它从生成文本中提取答案，并与数据集答案比较。
模型奖励配方改用其配置的奖励模型。

通过所选 YAML 配方配置多轮交互、聊天模板、
轮次上限及观察预算，也可使用 CLI 覆盖本次运行的这些设置。

rollout 配置见 [vLLM 指南](../../docs/vllm_rollout.zh.md)。
