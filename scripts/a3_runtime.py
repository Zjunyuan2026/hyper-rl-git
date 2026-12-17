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
"""Prepare and verify private A3 runtime files inside a single validation run."""
import importlib
import importlib.metadata
import importlib.util
import inspect
import os
from pathlib import Path
import runpy
import shutil
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


_VENDOR = Path("_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe")
_EXTENSIONS = ("block_sparse_attention", "npu_all_gather_quant_matmul", "apply_rotary_pos_emb",
               "apply_rotary_pos_emb_grad", "inplace_partial_rotary_mul", "mhc_post", "mhc_post_backward")


def _package(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    if not spec or not spec.origin:
        raise RuntimeError(f"Missing A3 runtime package: {name}")
    return Path(spec.origin).resolve().parent


def _chunk_hc_pre(model: Path) -> None:
    """Limit each tiny V4.1 HcPre launch to the row count verified on A3."""
    source = model.read_text(encoding="utf-8")
    signature = "    def hc_pre(self, x, hc_fn, hc_scale, hc_base, pre_mix=None):"
    if source.count(signature + "\n        return torch.ops._C_ascend.npu_hc_pre_v3(") != 1:
        raise RuntimeError(f"Unexpected V4.1 HcPre implementation in {model}")
    # Even finite 64-row launches can corrupt the pre coefficients on A3.
    wrapper = """
        chunk_rows = 32
        if x.shape[0] <= chunk_rows:
            return self._hc_pre_native(x, hc_fn, hc_scale, hc_base, pre_mix)
        parts = []
        for start in range(0, x.shape[0], chunk_rows):
            rows = slice(start, start + chunk_rows)
            mix = None if pre_mix is None else pre_mix[rows]
            parts.append(self._hc_pre_native(x[rows], hc_fn, hc_scale, hc_base, mix))
        return tuple(torch.cat(group, dim=0) for group in zip(*parts))

"""
    native = signature.replace("def hc_pre(", "def _hc_pre_native(")
    model.write_text(source.replace(signature, signature + wrapper + native), encoding="utf-8")
    print("[V41] private HcPre chunk_rows=32", flush=True)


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


def _stage_packages(dest: Path, runtime: dict) -> None:
    """Copy regular files, including native libraries, without links back to the installation."""
    for name in ("vllm", "vllm_ascend"):
        source = _package(name)
        if source.name != name or dest.resolve().is_relative_to(source):
            raise ValueError(f"Unexpected {name} source: {source}")
        print(f"[V41] staging {source} -> {dest / name}", flush=True)
        shutil.copytree(source, dest / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    engine = dest / "vllm/v1/engine/async_llm.py"
    engine.write_text(runtime["patch_async_shutdown"](engine.read_text()))
    _chunk_hc_pre(dest / "vllm_ascend/models/deepseek_v41/model.py")
    _patch_reload_fallback(dest / "vllm/model_executor/model_loader/reload/layerwise.py")
    vendor = dest / "vllm_ascend" / _VENDOR
    stage = runtime["STAGE"]
    header = stage / "custom_transformer_impl/ascendc/hc_pre/hc_pre_m_k_split_core.h"
    if "curRowFactor * tilingData->hcMult, curDFactor" not in header.read_text():
        raise RuntimeError("Missing HcPre tail-row fix")
    for item in runtime["ITEMS"]:
        src, dst = stage / item, vendor / item
        if not dst.resolve().is_relative_to(vendor.resolve()) or not dst.exists():
            raise ValueError(f"Unexpected HcPre destination: {dst}")
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
        files = src.rglob("*") if src.is_dir() else [src]
        for path in files:
            if path.is_file() and runtime["digest"](path) != runtime["digest"](vendor / path.relative_to(stage)):
                raise RuntimeError(f"HcPre verification failed: {path}")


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


def _builders(root: Path, base: type) -> dict:
    """Find native builders by extension name without assuming class names in the installed CANN release."""
    builders = {}
    stems = tuple(name.removeprefix("npu_") for name in _EXTENSIONS)
    for file in sorted(root.rglob("*.py")):
        if "op_builder" not in file.relative_to(root).parts and not any(stem in file.stem for stem in stems):
            continue
        source = file.read_text(encoding="utf-8")
        if "OpBuilder" not in source or not any(stem in source or stem in file.stem for stem in stems):
            continue
        module = importlib.import_module(".".join(file.relative_to(root.parent).with_suffix("").parts))
        for cls in tuple(vars(module).values()):
            if not inspect.isclass(cls) or cls is base or not issubclass(cls, base) or inspect.isabstract(cls):
                continue
            try:
                inspect.signature(cls).bind()
            except TypeError:
                continue
            builder = cls()
            if builder.name in _EXTENSIONS:
                builders[builder.name] = builder
        if len(builders) == len(_EXTENSIONS):
            break
    missing = sorted(set(_EXTENSIONS) - builders.keys())
    if missing:
        raise RuntimeError(f"Cannot find CANN builders for {missing} under {root}")
    return builders


def _prepare_ops() -> None:
    """Use the installed builders and their normal Ninja dependency checks before torchrun."""
    from cann_ops_transformer.op_builder.builder import OpBuilder

    cache = Path(os.environ["TORCH_EXTENSIONS_DIR"])
    builders = _builders(_package("cann_ops_transformer"), OpBuilder)
    print(f"[V41] preparing {len(builders)} CANN extensions under {cache}", flush=True)
    for name in _EXTENSIONS:
        output = cache / name / (name + ".so")
        previous = output.stat().st_mtime_ns if output.is_file() else None
        builders[name].load(verbose=True)
        action = "reused" if output.stat().st_mtime_ns == previous else "built"
        print(f"[V41] {action} {output}", flush=True)


def _verify(dest: Path, repo: Path) -> None:
    # Import only in the verification process after its module search path has been set.
    import torch
    import torch_npu  # pylint: disable=unused-import
    import patch_topk_softplus_sqrt
    from acl.rt import memcpy

    if not callable(memcpy):
        raise RuntimeError("CANN acl.rt.memcpy is unavailable")
    print("[V41] CANN acl.rt.memcpy ready", flush=True)

    for name, root in (("vllm", dest), ("vllm_ascend", dest), ("hyper_rl", repo)):
        actual = _package(name)
        if actual != (root / name).resolve():
            raise RuntimeError(f"Wrong {name} import: {actual}")
    hooks = importlib.metadata.entry_points(group="vllm.general_plugins", name="hyper_rl")
    if len(hooks) != 1 or not callable(next(iter(hooks)).load()):
        raise RuntimeError("Cannot load Hyper-RL vLLM plugin")
    patch_topk_softplus_sqrt.install()
    if not torch.npu.is_available() or torch.npu.device_count() < 8:
        raise RuntimeError("Expected at least eight visible NPUs")
    print("[V41] private runtime, plugin, router and NPUs ready", flush=True)


if __name__ == "__main__":
    mode, directory = sys.argv[1:]
    checkout = Path(__file__).resolve().parents[1]
    private = Path(directory).resolve()
    if mode == "stage":
        _stage_packages(private, runpy.run_path("/home/rl/validate.py"))
        _plugin_metadata(private, checkout)
    elif mode in ("verify", "prepare"):
        _verify(private, checkout)
        if mode == "prepare":
            _prepare_ops()
    else:
        raise ValueError(mode)
