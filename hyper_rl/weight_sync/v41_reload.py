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
"""Validate V4.1 attention sinks while preserving vLLM kernel storage."""
from contextlib import contextmanager
from contextvars import ContextVar
import logging
from typing import Any, Iterator

import torch


_V41_STATIC_BUFFERS = {
    "DeepseekV41Model": {"engram_rotation"},
    "ComplexExpRotaryEmbedding": {"full_rope_cos", "full_rope_sin"},
    "DeepseekV41Compressor": {"_ring_pooled"},
    "AscendNgramHashState": {"token_map", "primes", "offsets", "multipliers"},
}
_V41_RELOAD = ContextVar("v41_reload", default=None)


def v41_restored_layer(layer: Any) -> bool:
    """Classify restored tensors only inside the current V4.1 publication."""
    sinks = _V41_RELOAD.get()
    if sinks is None:
        return False
    kind = type(layer).__name__
    params = set(layer._parameters)
    buffers = set(layer._buffers)
    if layer in sinks:
        # Checked against the actual incoming shard before acknowledging the version.
        return params | buffers == {"attn_sink"}
    if kind == "AscendParallelEngramEmbedding":
        return params == {"weight"} and not buffers
    return not params and bool(buffers) and buffers <= _V41_STATIC_BUFFERS.get(kind, set())


def _v41_sink_targets(model: Any, incoming: dict, rank: int, size: int) -> dict:
    """Resolve both the attention owner and its sparse kernel's sink alias."""
    # Use the same checkpoint namespace as _deepseek_v41_expected_checkpoint_names.
    owners = {}
    for path, module in model.named_modules():
        key = path.removeprefix("language_model.") + ".attn_sink"
        if key in incoming:
            if key in owners:
                raise RuntimeError(f"Ambiguous V4.1 attention owner for {key}")
            owners[key] = module
    targets = {}
    for name, value in incoming.items():
        if name not in owners:
            raise RuntimeError(f"Missing V4.1 attention owner for {name} on {type(model).__name__}")
        attention = owners[name]
        for layer in attention.modules():
            if layer is attention or type(layer).__name__ == "AscendDeepseekSparseAttention":
                targets[layer] = (name, value, rank, size)
    return targets


@torch.no_grad()
def _verify_v41_sinks(targets: dict) -> None:
    """Refresh stale restored sink tensors in place without replacing graph storage."""
    for layer, (name, value, rank, size) in targets.items():
        sink = getattr(layer, "attn_sink", None)
        if sink is None and type(layer).__name__ == "AscendDeepseekSparseAttention":
            continue
        if sink is None or sink.is_meta:
            raise RuntimeError(f"Missing restored {name}")
        if sink.shape != value.shape:
            if value.ndim != 1 or sink.ndim != 1 or value.numel() != sink.numel() * size:
                raise RuntimeError(f"Unexpected {name} shard: {sink.shape} vs {value.shape}, TP={size}")
            value = value.chunk(size)[rank]
        expected = value.to(device=sink.device, dtype=sink.dtype)
        if not torch.isfinite(expected).all().item():
            raise RuntimeError(f"Non-finite {name} on TP rank {rank}")
        if not torch.equal(sink, expected):
            sink.copy_(expected)
            if not torch.equal(sink, expected):
                raise RuntimeError(f"Failed to restore {name} on TP rank {rank}")


@contextmanager
def verify_sink_reload(model: Any, incoming: dict) -> Iterator[None]:
    """Keep fallback handling local to the V4.1 reload and verify before version publication."""
    if not incoming:
        yield
        return
    from vllm.distributed import get_tp_group  # pylint: disable=C0415

    tp = get_tp_group()
    targets = _v41_sink_targets(model, incoming, tp.rank_in_group, tp.world_size)
    token = _V41_RELOAD.set(targets)
    try:
        yield
        _verify_v41_sinks(targets)
        logging.getLogger(__name__).info("[V41] verified attention sinks=%d tp_rank=%d", len(targets), tp.rank_in_group)
    finally:
        _V41_RELOAD.reset(token)
