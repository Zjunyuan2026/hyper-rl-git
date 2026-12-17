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
"""Eager operators for the text-only DeepSeek V4.1 tiny Ascend example."""
import os
from typing import Any

import torch


def topk_hash_softplus_sqrt(
    topk_weights: torch.Tensor, topk_indices: torch.Tensor, token_expert_indices: torch.Tensor | None,
    gating_output: torch.Tensor, renormalize: bool = False, routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None, input_tokens: torch.Tensor | None = None,
    hash_indices_table: torch.Tensor | None = None, is_padding: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None, image_sentinel_lo: int = 0,
) -> None:
    """Apply bias only to expert selection and write the original scores."""
    logits = gating_output.float()
    scores = torch.where(logits > 20, logits, torch.log1p(torch.exp(-logits.abs())) + logits.clamp_min(0))
    scores = torch.nan_to_num(scores.sqrt(), nan=0.0)
    count = topk_weights.shape[-1]
    if hash_indices_table is not None:
        if input_tokens is None:
            raise ValueError("Hash routing requires token IDs")
        ids = hash_indices_table[input_tokens.long()][:, :count].long()
    else:
        selection = scores if e_score_correction_bias is None else scores + e_score_correction_bias.float()
        ids = selection.argsort(dim=-1, descending=True)[:, :count].sort(dim=-1).values
    weights = scores.gather(1, ids)
    if renormalize:
        total = weights.sum(-1, keepdim=True)
        weights = weights / torch.where(total > 0, total, torch.ones_like(total))
    if is_padding is not None:
        mask = is_padding.bool().view(-1, 1)
        ids = ids.masked_fill(mask, -1)
        weights = weights.masked_fill(mask, 0)
    topk_weights.copy_(weights * routed_scaling_factor)
    topk_indices.copy_(ids)
    if token_expert_indices is not None:
        token_expert_indices.copy_(ids)


def _torch_hc_pre(self, x, hc_fn, hc_scale, hc_base, pre_mix=None):
    from hyper_parallel.components.functional.sinkhorn import sinkhorn_knopps

    streams = x.float()
    flat = streams.flatten(1)
    normalized = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
    width = self.hc_mult
    logits = torch.nn.functional.linear(normalized, hc_fn.float())
    sizes = (width, width, width * width)
    pre, post, comb = (part * hc_scale[i] + bias for i, (part, bias) in
                       enumerate(zip(logits.split(sizes, -1), hc_base.split(sizes))))
    comb = sinkhorn_knopps(comb.reshape(-1, width, width), self.hc_sinkhorn_iters, self.hc_eps)
    # V4.1 collapses with the previous boundary's coefficients.
    hidden = x[:, 0].contiguous() if pre_mix is None else (streams * pre_mix.unsqueeze(-1)).sum(1).to(x.dtype)
    return hidden, 2 * post.sigmoid(), comb, pre.sigmoid() + self.hc_eps


def install_hc_pre(decoder: Any) -> None:
    """Use native chunks only on images with a corrected premix kernel."""
    mode = os.environ.get("V41_HCPRE", "torch")
    if mode == "torch":
        decoder.hc_pre = _torch_hc_pre
        return
    if mode != "native32":
        raise ValueError("V41_HCPRE must be torch or native32")
    native = decoder.hc_pre

    def chunked(self, x, hc_fn, hc_scale, hc_base, pre_mix=None):
        if len(x) <= 32:
            return native(self, x, hc_fn, hc_scale, hc_base, pre_mix)
        parts = []
        for start in range(0, len(x), 32):
            rows = slice(start, start + 32)
            mix = None if pre_mix is None else pre_mix[rows]
            parts.append(native(self, x[rows], hc_fn, hc_scale, hc_base, mix))
        return tuple(torch.cat(group, dim=0) for group in zip(*parts))

    decoder.hc_pre = chunked
