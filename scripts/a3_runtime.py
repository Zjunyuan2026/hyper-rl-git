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
import importlib.metadata
import importlib.util
from pathlib import Path
import runpy
import shutil
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


_VENDOR = Path("_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe")


def _package(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    if not spec or not spec.origin:
        raise RuntimeError(f"Missing A3 runtime package: {name}")
    return Path(spec.origin).resolve().parent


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
    elif mode == "verify":
        _verify(private, checkout)
    else:
        raise ValueError(mode)
