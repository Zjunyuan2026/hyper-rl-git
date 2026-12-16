# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Check the synchronous V4.1 recipe before starting either distributed role."""
import json
from pathlib import Path
from typing import Any, Mapping


def _text(path: str) -> dict[str, Any]:
    config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    return config.get("text_config", config)


def validate_v41_parallel(config: Mapping[str, Any], weights_path: str) -> None:
    """Validate the native CSA2, fused expert and dense-logit contracts."""
    train = config["train"]
    mesh = train["accelerator"]
    vllm = config["rollout"].get("vllm", {})
    if vllm.get("deployment") != "colocated" or vllm.get("model_implementation", "native") != "native":
        raise ValueError("DeepSeek-V4.1 requires colocated native vLLM")
    for section, key in ((mesh, "tp"), (mesh, "dp_shard"), (mesh, "ep"), (mesh, "edp_shard"),
                         (vllm, "data_parallel_size"), (vllm, "tensor_parallel_size")):
        value = section.get(key, 1 if key in ("tp", "ep", "edp_shard") else None)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"DeepSeek-V4.1 requires positive integer {key}, got {value!r}")
    tp, ep = mesh.get("tp", 1), mesh.get("ep", 1)
    if train["micro_batch_size"] != 1 or mesh.get("loss_parallel", False):
        raise ValueError("DeepSeek-V4.1 requires micro_batch_size=1 and loss_parallel=false")
    if tp > 1 and ep == 1:
        raise ValueError("DeepSeek-V4.1 fused gate/up requires ep>1 for TP with the native expert plan")
    world = mesh["dp_shard"] * tp
    if mesh.get("cp", 1) != 1 or mesh.get("pp", 1) != 1:
        raise ValueError("DeepSeek-V4.1 packed GRPO requires CP=PP=1")
    if world != vllm["data_parallel_size"] * vllm["tensor_parallel_size"]:
        raise ValueError("DeepSeek-V4.1 colocated trainer and rollout DP*TP must match")
    if ep == 1 and mesh.get("edp_shard", 1) != 1:
        raise ValueError("edp_shard > 1 requires ep > 1")
    if world % (ep * mesh.get("edp_shard", 1)):
        raise ValueError("ep * edp_shard must divide training world size")
    trainer = _text(weights_path)
    rollout = _text(vllm.get("model_path") or weights_path)
    for key in ("num_hidden_layers", "n_routed_experts", "num_experts_per_tok", "hidden_size", "vocab_size",
                "num_attention_heads", "index_n_heads", "o_groups", "moe_intermediate_size", "hc_mult"):
        if key in trainer and key in rollout and trainer[key] != rollout[key]:
            raise ValueError(f"DeepSeek-V4.1 {key} mismatch: trainer={trainer[key]}, rollout={rollout[key]}")
    for key in ("n_routed_experts", "num_experts_per_tok"):
        if not isinstance(trainer.get(key), int):
            raise ValueError(f"Expected integer {key} in {weights_path}/config.json")
    experts = trainer["n_routed_experts"]
    if not 0 < trainer["num_experts_per_tok"] <= experts:
        raise ValueError(f"num_experts_per_tok must be in [1, {experts}]")
    if experts % ep:
        raise ValueError(f"ep={ep} must divide n_routed_experts={experts}")
    ratios = trainer.get("v41_compress_ratios")
    if ratios is not None and len(ratios) != trainer["num_hidden_layers"]:
        raise ValueError("Expected one v41_compress_ratios entry per retained layer")
    for role, degree in (("trainer", tp), ("rollout", vllm["tensor_parallel_size"])):
        for key in ("num_attention_heads", "o_groups", "index_n_heads"):
            if key == "index_n_heads" and trainer.get("v41_index_source_layer_ids") == []:
                continue
            size = trainer.get(key, rollout.get(key))
            if size is not None and size % degree:
                raise ValueError(f"DeepSeek-V4.1 {role} TP={degree} must divide {key}={size}")
