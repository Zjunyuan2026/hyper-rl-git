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
import re
import shutil
import sys
import tomllib

from hyper_rl.config.deepseek_v41 import validate_v41_parallel
from hyper_rl.config.loader import load_config


def _view(source: Path, target: Path, *files: str) -> list[Path]:
    """Copy editable files first, then link unchanged siblings and subtrees."""
    if target.is_relative_to(source):
        raise ValueError(f"Choose a log directory outside {source}")
    target.mkdir()
    for name in files:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target / name)
    for directory, _, _ in list(os.walk(target)):
        parent = Path(directory)
        for item in (source / parent.relative_to(target)).iterdir():
            link = parent / item.name
            if item.name != "__pycache__" and not link.exists():
                link.symlink_to(item, target_is_directory=item.is_dir())
    return [target / name for name in files]


def _prepare_models(root: Path, hf: Path, rollout: Path) -> int:
    """Link checkpoints read-only and redirect both configs to the same Engram data."""
    assets = Path(os.environ.get("ENGRAM_ASSETS") or hf / "engram_assets.json").resolve()
    spec = json.loads((rollout / "config.json").read_text())["text_config"]
    if not assets.is_file() and not os.environ.get("ENGRAM_ASSETS"):
        from hyper_parallel.models.deepseek_v41.tools.prepare_deepseek_v41_assets import prepare_deepseek_v41_assets

        # The exported rollout checkpoint already has the reduced head width.
        assets = root / "engram_assets.json"
        prepare_deepseek_v41_assets(rollout, assets, parameter_divisor=1, bucket_base=spec["v41_engram_bucket_base"],
                                    table_pad_multiple=spec["v41_engram_table_pad_multiple"])
    metadata = json.loads(assets.read_text())
    for role, path in (("hf", hf), ("rollout", rollout)):
        if not (path / "tokenizer.json").is_file() or not any(path.glob("*.safetensors")):
            raise ValueError(f"Expected a separate {role} checkpoint with tokenizer and safetensors in {path}")
        config_path, = _view(path, root / role, "config.json")
        config = json.loads(config_path.read_text())
        text = config.get("text_config", config)
        if (text["num_hidden_layers"], text["n_routed_experts"], text["hc_mult"]) != (4, 4, 4):
            raise ValueError(f"Expected a DeepSeek V4.1 4L/4E checkpoint in {path}")
        if (metadata["layer_ids"] != text["v41_engram_layer_ids"]
                or metadata["num_embeddings"] != text["v41_engram_num_embeddings"]):
            raise ValueError(f"Engram assets do not match {path}")
        text["v41_engram_assets_path"] = str(assets)
        config_path.write_text(json.dumps(config))
    return spec["engram_n_heads"]


def _patch_reload_fallback(path: Path) -> None:
    """Inspect the restored keys before reporting a missing layer in the private vLLM copy."""
    source = path.read_text(encoding="utf-8")
    pattern = (r"^            if info\.load_numel_total > 0:[^\n]*\n"
               r'                logger\.warning\("%s: Failed to load weights", layer\.__class__\.__name__\)\n'
               r"            _place_kernel_tensors\(layer, info\)$")
    patched, count = re.subn(pattern, """            _place_kernel_tensors(layer, info)
            if info.load_numel_total > 0:
                from hyper_rl.weight_sync.v41_reload import v41_restored_layer
                if not v41_restored_layer(layer):
                    logger.warning("%s: Failed to load weights", layer.__class__.__name__)""", source, flags=re.MULTILINE)
    if count != 1:
        raise RuntimeError(f"Unexpected vLLM layerwise reload implementation in {path}")
    path.write_text(patched, encoding="utf-8")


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


def _package(root: Path, name: str, *files: str) -> list[Path]:
    spec = importlib.util.find_spec(name)
    if not spec or not spec.origin or not spec.submodule_search_locations:
        raise ImportError(f"Image is missing package {name}")
    return _view(Path(spec.origin).resolve().parent, root / name, *files)


def _stage(root: Path) -> None:
    _plugin_metadata(root, Path(__file__).resolve().parents[3])
    engine, reload_path, ops = _package(root, "vllm", "v1/engine/async_llm.py",
                                        "model_executor/model_loader/reload/layerwise.py", "_custom_ops.py")
    decoder, = _package(root, "vllm_ascend", "models/deepseek_v41/model.py")
    _shutdown_order(engine)
    _patch_reload_fallback(reload_path)
    if "class DeepseekV41DecoderLayer(" not in decoder.read_text():
        raise RuntimeError("Expected vLLM-Ascend 0.30 with the V4.1 decoder")
    ops.write_text(ops.read_text() + "\nfrom hyper_rl.rollout.v41_tiny import topk_hash_softplus_sqrt\n")
    decoder.write_text(decoder.read_text() + "\nfrom hyper_rl.rollout.v41_tiny import install_hc_pre\n"
                       "install_hc_pre(DeepseekV41DecoderLayer)\n")


if __name__ == "__main__":
    work = Path(sys.argv[1]).resolve()
    heads = _prepare_models(work, Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
    cfg = load_config(sys.argv[4], sys.argv[5:])
    validate_v41_parallel(cfg, cfg["model"]["weights_path"])
    if not Path(cfg["data"]["train_path"]).is_file():
        raise FileNotFoundError(cfg["data"]["train_path"])
    if heads % cfg["rollout"]["vllm"]["tensor_parallel_size"]:
        raise ValueError(f"Rollout TP must divide the {heads} Engram heads for this recipe")
    _stage(work)
    print("[V41] model and runtime preflight passed")
