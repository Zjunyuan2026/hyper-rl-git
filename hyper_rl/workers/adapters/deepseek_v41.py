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
"""Dense-batch adaptation for the packed DeepSeek-V4.1 training model.

Hyper-RL actors move densely padded ``[batch, sequence]`` rows with an
attention mask, while DeepSeek-V4.1 expects one packed stream with compact
``cu_seq_lens`` boundaries. This adapter converts dense batches on the fly
and repacks logits back into the caller's coordinates. It must wrap the
finalized model before FSDP discovers its modules so that HSDP roots, weight
sync state-dict names, and engram host state keep working unchanged.
"""

from __future__ import annotations

from functools import wraps
from typing import Any

import torch


def _dense_rows_to_packed(sequences: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten left-aligned dense rows into one stream with cu_seq_lens."""
    lengths = attention_mask.sum(dim=-1)
    if bool((lengths == 0).any()):
        raise ValueError("DeepSeek-V4.1 packed rows must contain at least one token")
    keep = attention_mask.to(dtype=torch.bool)
    packed_ids = sequences[keep].unsqueeze(0)
    cu_seq_lens = torch.zeros(int(lengths.numel()) + 1, dtype=torch.long, device=sequences.device)
    torch.cumsum(lengths.to(dtype=torch.long), dim=0, out=cu_seq_lens[1:])
    return packed_ids, cu_seq_lens


def _scatter_packed_logits(logits: torch.Tensor, sequences: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Restore packed ``[1, total, vocab]`` logits to the dense batch layout."""
    batch_size, padded_length = sequences.shape
    keep = attention_mask.to(dtype=torch.bool)
    result = logits.new_zeros(batch_size, padded_length, logits.shape[-1])
    result[keep] = logits[0]
    return result


def bind_dense_batch_forward(model: torch.nn.Module, *, sequence_multiple: int = 1) -> torch.nn.Module:
    """Accept dense ``[batch, sequence]`` inputs on the packed V4.1 forward.

    Rows are flattened into one stream (right padding dropped) and the stream
    is treated as a single document. Callers must keep one document per
    forward (``micro_batch_size=1``) to preserve per-document semantics.
    """
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    architectures = tuple(getattr(getattr(model, "config", None), "architectures", ()) or ())
    if model_type not in ("deepseek_v41", "deepseek_v4") or (
            "DeepseekV41ForCausalLM" not in architectures and "DeepseekV4ForCausalLM" not in architectures):
        raise ValueError("Dense batch adaptation requires the DeepSeek-V4(.1) training model")
    if getattr(model, "rl_dense_batch_forward", False):
        return model
    if getattr(model, "model", None) is None:
        raise ValueError("Dense batch adaptation requires a causal-LM backbone")
    if sequence_multiple > 1 and "DeepseekV41ForCausalLM" in architectures:
        # CSA2 masks TP-reduced scores in place. Only the discrete selection
        # returns integer IDs; projections and auxiliary losses still need autograd.
        for module in model.modules():
            if any(cls.__name__ == "CSA2Indexer" for cls in type(module).__mro__):
                module._select_indices = torch.no_grad()(module._select_indices)
    original_forward = model.forward

    @wraps(original_forward)
    def dense_forward(
        input_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        use_cache: bool = None,
        **kwargs: Any,
    ):
        if use_cache:
            raise ValueError("RL DeepSeek-V4.1 batches do not use a KV cache")
        if (input_ids is None or attention_mask is None
                or input_ids.dim() != 2 or input_ids.shape != attention_mask.shape):
            # Config-shaped or already packed calls pass through unchanged.
            return original_forward(
                input_ids=input_ids if input_ids is not None else kwargs.get("input_ids"),
                attention_mask=None if (
                    isinstance(attention_mask, torch.Tensor) and attention_mask.dim() != 2
                ) else attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )
        if input_ids.shape[0] != 1:
            raise ValueError("DeepSeek packed RL requires one document per forward (micro_batch_size=1)")
        packed_ids, _ = _dense_rows_to_packed(input_ids, attention_mask)
        valid = packed_ids.shape[1]
        # TP-extend-EP splits tokens even without dense sequence parallelism.
        # Align after compaction, keeping all synthetic tokens strictly causal and trailing.
        padding = (-valid) % sequence_multiple
        if position_ids is not None:
            position_ids = position_ids.expand_as(input_ids)[attention_mask.bool()].unsqueeze(0)
        if padding:
            pad_id = getattr(model.config, "pad_token_id", None) or 0
            packed_ids = torch.nn.functional.pad(packed_ids, (0, padding), value=pad_id)
            offsets = torch.arange(packed_ids.shape[1], device=packed_ids.device).unsqueeze(0)
            kwargs["router_token_mask"] = offsets < valid
            if position_ids is None:
                position_ids = offsets
            else:
                tail = position_ids[:, -1:] + offsets[:, :padding] + 1
                position_ids = torch.cat((position_ids, tail), dim=1)
        outputs = original_forward(
            input_ids=packed_ids,
            attention_mask=None,
            position_ids=position_ids,
            use_cache=False,
            **kwargs,
        )
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
        if logits.shape[:2] != packed_ids.shape:
            raise RuntimeError(f"Expected complete DeepSeek logits for {packed_ids.shape}, got {logits.shape}")
        if valid != input_ids.shape[1] or padding:
            restored = _scatter_packed_logits(logits[:, :valid], input_ids, attention_mask)
            if isinstance(outputs, dict):
                outputs["logits"] = restored
            else:
                outputs.logits = restored
        return outputs

    model.forward = dense_forward
    model.rl_dense_batch_forward = True
    return model


__all__ = ["bind_dense_batch_forward"]
