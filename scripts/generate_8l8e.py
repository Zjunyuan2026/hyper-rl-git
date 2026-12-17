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
"""Build a random 8L8E V4.1 test pair from an existing 4L4E tokenizer and config."""
import argparse
import json
from pathlib import Path
import runpy
import shutil
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def convert_weights(hf, vl, rename):
    """Validate unique keys, finite values and serialized equality after Engram casting."""
    tensors = {}
    for file in sorted(hf.glob("*.safetensors")):
        with safe_open(str(file), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                name = key if key == "lm_head.weight" else rename(key)
                if name in tensors:
                    raise ValueError(f"Duplicate key after conversion: {key} -> {name}")
                value = reader.get_tensor(key)
                if ".engram.embed.weight" in name:
                    value = value.bfloat16()
                if value.is_floating_point() and not torch.isfinite(value).all():
                    raise ValueError(f"Nonfinite tensor: {key}")
                tensors[name] = value.contiguous()
    if "lm_head.weight" not in tensors:
        raise ValueError(f"Missing output head: {[k for k in tensors if 'head.weight' in k]}")
    for layer in range(8):
        if not any(k.endswith(f"layers.{layer}.self_attn.attn_sink") for k in tensors):
            raise ValueError(f"Missing attention sink in layer {layer}")
    file = vl / "model.safetensors"
    save_file(tensors, str(file))
    size = sum(t.numel() * t.element_size() for t in tensors.values())
    write_json(vl / "model.safetensors.index.json",
               {"metadata": {"total_size": size}, "weight_map": dict.fromkeys(tensors, file.name)})
    with safe_open(str(file), framework="pt", device="cpu") as reader:
        if set(reader.keys()) != set(tensors):
            raise ValueError("Converted checkpoint keys differ")
        for key, expected in tensors.items():
            actual = reader.get_tensor(key)
            if actual.dtype != expected.dtype or not torch.equal(actual, expected):
                raise ValueError(f"Serialized weight mismatch: {key}")
    print(f"Verified {len(tensors)} tensors, {size} bytes, 8 attention sinks")


def build(args, work):
    from hyper_parallel.models.deepseek_v41.adapter.validation.cropped_model import build_cropped_deepseek_v41
    from hyper_parallel.models.deepseek_v41.tools.prepare_deepseek_v41_assets import prepare_deepseek_v41_assets

    rename = runpy.run_path(str(args.converter))["convert_name"]
    raw, hf, vl = (work / name for name in ("config", "hf", "vllm"))
    for dest in (raw, hf, vl):
        dest.mkdir()
        for name in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
            shutil.copyfile(args.source / name, dest / name)
    cfg = json.loads((args.source / "config.json").read_text())
    text = cfg["text_config"]
    if (text["num_hidden_layers"], text["n_routed_experts"]) != (4, 4):
        raise ValueError("Expected the 4L4E vLLM template")
    for key in list(text):
        if key.startswith("v41_") or key == "engram_num_embeddings":
            del text[key]
    text.update(num_hidden_layers=8, n_routed_experts=8, compress_ratios=[2] * 8,
                kv_source_layer_ids=[0], index_source_layer_ids=[0, 7], candidate_source_layer_id=0,
                engram_layer_ids=[1, 3], engram_n_heads=2)
    cfg["vision_config"]["num_hidden_layers"] = 1
    write_json(raw / "config.json", cfg)
    print("[1/3] Rebuilding Engram assets")
    assets = hf / "engram_assets.json"
    prepare_deepseek_v41_assets(raw, assets, parameter_divisor=1, bucket_base=4096, table_pad_multiple=16)
    print("[2/3] Initializing 8L8E with seed 42")
    torch.manual_seed(42)
    model = build_cropped_deepseek_v41(
        config_path=str(raw), engram_assets_path=str(assets), num_hidden_layers=8,
        num_routed_experts=8, text_parameter_divisor=1, exercise_post_training_indexer=True,
        torch_dtype="float32", load_base_model=False,
    )
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    model.save_pretrained(hf, safe_serialization=True)
    del model
    train = json.loads((hf / "config.json").read_text())
    for name in ("num_hidden_layers", "n_routed_experts", "num_experts_per_tok", "vocab_size"):
        if train[name] != text[name]:
            raise ValueError(f"HF config mismatch: {name}")
    train["v41_engram_assets_path"] = str(args.output / "hf/engram_assets.json")
    write_json(hf / "config.json", train)
    text.update({k: v for k, v in train.items() if k.startswith(("v41_", "engram_"))})
    for name in ("compress_ratios", "index_source_layer_ids", "kv_source_layer_ids",
                 "engram_layer_ids", "engram_num_embeddings", "candidate_source_layer_id"):
        text[name] = train["v41_" + name]
    cfg["vision_config"]["num_hidden_layers"] = 0
    write_json(vl / "config.json", cfg)
    shutil.copyfile(args.source / "generation_config.json", vl / "generation_config.json")
    print("[3/3] Exporting and verifying vLLM weights")
    convert_weights(hf, vl, rename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default="/home/rl/models/DeepSeek/DeepSeek-V41-tiny-4L-4E-vllm")
    parser.add_argument("--converter", type=Path, default="/home/rl/experiments/dsv41_tiny/make_vllm_checkpoint.py")
    parser.add_argument("--output", type=Path, default="/home/rl/results/models/DeepSeek-V41-tiny-8L-8E")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output = args.output.absolute()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".build-") as tmp:
        work = Path(tmp) / "pair"
        work.mkdir()
        build(args, work)
        work.rename(args.output)
    print("HF:", args.output / "hf")
    print("vLLM:", args.output / "vllm")
    print("8L8E GENERATION PASSED")


if __name__ == "__main__":
    main()
