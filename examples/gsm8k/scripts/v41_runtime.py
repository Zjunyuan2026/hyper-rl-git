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
"""Build a disposable runtime for the 4L/4E example without editing the image or checkpoints."""
import ast
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tomllib

from hyper_rl.config.deepseek_v41 import validate_v41_parallel
from hyper_rl.config.loader import load_config


def _model_view(source: Path, target: Path, assets: Path, metadata: dict) -> None:
    config = json.loads((source / "config.json").read_text())
    text = config.get("text_config", config)
    if text["num_hidden_layers"] != 4 or text["n_routed_experts"] != 4 or text["hc_mult"] != 4:
        raise ValueError(f"Expected a DeepSeek V4.1 4L/4E checkpoint in {source}")
    if (metadata["layer_ids"] != text["v41_engram_layer_ids"]
            or metadata["num_embeddings"] != text["v41_engram_num_embeddings"]):
        raise ValueError(f"Engram assets do not match {source}")
    text["v41_engram_assets_path"] = str(assets)
    target.mkdir()
    for item in source.iterdir():
        if item.name != "config.json":
            (target / item.name).symlink_to(item, target_is_directory=item.is_dir())
    (target / "config.json").write_text(json.dumps(config))


def _prepare_models(root: Path, hf: Path, rollout: Path) -> None:
    for path in (hf, rollout):
        if not (path / "tokenizer.json").is_file() or not any(path.glob("*.safetensors")):
            raise ValueError(f"Expected tokenizer and safetensors in {path}")
        if root.is_relative_to(path):
            raise ValueError("Choose a log directory outside the model directories")
    assets = Path(os.environ.get("ENGRAM_ASSETS") or hf / "engram_assets.json").resolve()
    if not assets.is_file() and not os.environ.get("ENGRAM_ASSETS"):
        from hyper_parallel.models.deepseek_v41.tools.prepare_deepseek_v41_assets import prepare_deepseek_v41_assets

        text = json.loads((rollout / "config.json").read_text())["text_config"]
        assets = root / "engram_assets.json"
        # The exported rollout checkpoint already has the reduced head width.
        prepare_deepseek_v41_assets(rollout, assets, parameter_divisor=1,
                                    bucket_base=text["v41_engram_bucket_base"],
                                    table_pad_multiple=text["v41_engram_table_pad_multiple"])
    metadata = json.loads(assets.read_text())
    _model_view(hf, root / "hf", assets, metadata)
    _model_view(rollout, root / "rollout", assets, metadata)


def _patch_reload_fallback(path: Path) -> None:
    """Inspect the restored keys before reporting a missing layer in the private vLLM copy."""
    source = path.read_text(encoding="utf-8")
    warning = '                logger.warning("%s: Failed to load weights", layer.__class__.__name__)'
    restore = "            _place_kernel_tensors(layer, info)"
    guard = "            if info.load_numel_total > 0:"
    index = source.find(warning + "\n" + restore)
    start = source.rfind("\n", 0, index - 1) + 1
    if source.count(warning + "\n" + restore) != 1 or not source.startswith(guard, start):
        raise RuntimeError(f"Unexpected vLLM layerwise reload implementation in {path}")
    end = index + len(warning) + 1 + len(restore)
    replacement = restore + """
            if info.load_numel_total > 0:
                from hyper_rl.weight_sync.v41_reload import v41_restored_layer
                if not v41_restored_layer(layer):
                    logger.warning("%s: Failed to load weights", layer.__class__.__name__)"""
    path.write_text(source[:start] + replacement + source[end:], encoding="utf-8")


def _plugin_metadata(dest: Path, repo: Path) -> None:
    """Expose the checkout's declared vLLM entry point through this process's PYTHONPATH."""
    project = tomllib.loads((repo / "pyproject.toml").read_text())["project"]
    hook = project["entry-points"]["vllm.general_plugins"]["hyper_rl"]
    existing = importlib.metadata.entry_points(group="vllm.general_plugins", name="hyper_rl")
    if existing:
        if len(existing) != 1 or next(iter(existing)).value != hook:
            raise RuntimeError("Conflicting installed hyper_rl vLLM plugin")
        return
    version = project["version"]
    metadata = dest / f"hyper_rl-{version}.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(f"Metadata-Version: 2.1\nName: hyper_rl\nVersion: {version}\n")
    (metadata / "entry_points.txt").write_text(f"[vllm.general_plugins]\nhyper_rl = {hook}\n")


def _shutdown_order(path: Path) -> None:
    """Cancel the vLLM 0.30 output handler before stopping its producer."""
    source = path.read_text()
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "AsyncLLM")
    body = next(n.body for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "shutdown")
    engine = next(i for i, n in enumerate(body) if "engine_core.shutdown(" in ast.unparse(n))
    cancel = next(i for i, n in enumerate(body) if "cancel_task_threadsafe(handler)" in ast.unparse(n))
    if cancel < engine:
        return
    if cancel != engine + 2 or not ast.unparse(body[engine + 1]).startswith("handler ="):
        raise ValueError("Unexpected AsyncLLM.shutdown implementation")
    lines = source.splitlines(keepends=True)
    start, end = body[engine].lineno - 1, body[engine].end_lineno
    stop = body[cancel].end_lineno
    lines[start:stop] = lines[end:stop] + lines[start:end]
    path.write_text("".join(lines))


def _stage(root: Path) -> None:
    for name in ("vllm", "vllm_ascend"):
        spec = importlib.util.find_spec(name)
        if not spec or not spec.origin:
            raise ImportError(f"Image is missing {name}")
        source = Path(spec.origin).resolve().parent
        if source.name != name or root.is_relative_to(source):
            raise ValueError(f"Invalid package path {source}")
        shutil.copytree(source, root / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    _plugin_metadata(root, Path(__file__).resolve().parents[3])
    _shutdown_order(root / "vllm/v1/engine/async_llm.py")
    _patch_reload_fallback(root / "vllm/model_executor/model_loader/reload/layerwise.py")
    ops = root / "vllm/_custom_ops.py"
    decoder = root / "vllm_ascend/models/deepseek_v41/model.py"
    if "class DeepseekV41DecoderLayer(" not in decoder.read_text():
        raise RuntimeError("Expected vLLM-Ascend 0.30 with the V4.1 decoder")
    ops.write_text(ops.read_text() + "\nfrom hyper_rl.rollout.v41_tiny import topk_hash_softplus_sqrt\n")
    decoder.write_text(decoder.read_text() + "\nfrom hyper_rl.rollout.v41_tiny import install_hc_pre\n"
                       "install_hc_pre(DeepseekV41DecoderLayer)\n")


if __name__ == "__main__":
    work = Path(sys.argv[1]).resolve()
    _prepare_models(work, Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
    cfg = load_config(sys.argv[4], sys.argv[5:])
    validate_v41_parallel(cfg, cfg["model"]["weights_path"])
    if not Path(cfg["data"]["train_path"]).is_file():
        raise FileNotFoundError(cfg["data"]["train_path"])
    heads = json.loads((work / "rollout/config.json").read_text())["text_config"]["engram_n_heads"]
    if heads % cfg["rollout"]["vllm"]["tensor_parallel_size"]:
        raise ValueError(f"Rollout TP must divide the {heads} Engram heads for this recipe")
    _stage(work)
    print("[V41] model and runtime preflight passed")
