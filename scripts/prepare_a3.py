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
"""Stage an isolated A3 workspace from a local AscendJob template and validation assets.

Run on the HPFS host: python3 scripts/prepare_a3.py /path/to/job.json --name new-job
Only output/a3-shared inside this checkout is created. Models and data are mounted read-only.
"""
import argparse
import ast
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
from typing import Optional


SYSTEM = {"/etc/localtime", "/etc/ascend_install.info", "/usr/local/Ascend/driver",
          "/usr/local/dcmi", "/usr/local/bin/npu-smi"}
MODEL = "DeepSeek-V41-tiny-4L-4E"


def configure(job: dict, name: str, repo: Path) -> Path:
    """Retarget the two application mounts and return the original assets root."""
    if name == job["metadata"]["name"] or not re.fullmatch(r"[a-z0-9](?:[-a-z0-9]*[a-z0-9])?", name):
        raise ValueError("Supply a distinct DNS label for the new job")
    if job["kind"] != "AscendJob" or set(job["spec"]["replicaSpecs"]) != {"Master"}:
        raise ValueError("Expected a single Master AscendJob template")
    master = job["spec"]["replicaSpecs"]["Master"]
    spec = master["template"]["spec"]
    if master["replicas"] != 1 or len(spec["containers"]) != 1 or spec.get("initContainers"):
        raise ValueError("Expected one pod and one training container")
    container = spec["containers"][0]
    volumes = {item["name"]: item for item in spec["volumes"]}
    mounts = {item["mountPath"]: item for item in container["volumeMounts"]}
    if len(mounts) != len(container["volumeMounts"]) or set(mounts) != SYSTEM | {"/dev/shm", "/home/rl", "/repo"}:
        raise ValueError("Unexpected mounts in the supplied A3 template")
    if len(volumes) != len(mounts) or set(volumes) != {m["name"] for m in mounts.values()}:
        raise ValueError("Expected a separate volume for each mount")
    for path, mount in mounts.items():
        volume = volumes[mount["name"]]
        if "subPath" in mount or "subPathExpr" in mount:
            raise ValueError(f"Unsupported subpath for {path}")
        if path in SYSTEM and (volume["hostPath"]["path"] != path or not mount.get("readOnly")):
            raise ValueError(f"Expected a read-only system mount for {path}")
        expected = "emptyDir" if path == "/dev/shm" else "hostPath"
        if set(volume) != {"name", expected}:
            raise ValueError(f"Expected only {expected} for {path}")
    source = Path(volumes[mounts["/home/rl"]["name"]]["hostPath"]["path"]).resolve()
    for path, host in (("/repo", repo), ("/home/rl", repo / "output/a3-shared/runtime")):
        mounts[path]["readOnly"] = path == "/repo"
        volumes[mounts[path]["name"]]["hostPath"] = {"path": str(host), "type": "Directory"}
    container["workingDir"] = "/repo"
    job["metadata"]["name"] = name
    return source


def _locate(root: Path, required: tuple) -> Path:
    """Find a single directory containing the requested colocated artifacts."""
    if not root.is_dir():
        raise FileNotFoundError(f"Shared directory missing: {root}")
    first = Path(required[0])
    candidates = (p.parents[len(first.parts) - 1] for p in root.rglob(str(first)))
    matches = [parent for parent in candidates if all((parent / name).is_file() for name in required)]
    if len(matches) != 1:
        raise ValueError(f"Expected one directory containing {required} under {root}, found {matches}. "
                         "Specify --model-root and --dataset-root explicitly.")
    return matches[0]


def mount_assets(job: dict, models: Path, datasets: Path) -> None:
    """Keep existing in-container paths for the tokenizer and Engram assets."""
    spec = job["spec"]["replicaSpecs"]["Master"]["template"]["spec"]
    model_dir = _locate(models, (MODEL + "-hf/config.json", MODEL + "-vllm/config.json"))
    data_dir = _locate(datasets, ("train.parquet", "test.parquet"))
    for name, host, path in (("shared-v41", model_dir, "/home/rl/models/DeepSeek"),
                             ("shared-gsm8k", data_dir, "/home/rl/datasets/gsm8k-6400-500")):
        if any(volume["name"] == name for volume in spec["volumes"]):
            raise ValueError(f"Duplicate volume name {name}")
        spec["volumes"].append({"name": name, "hostPath": {"path": str(host.absolute()), "type": "Directory"}})
        spec["containers"][0]["volumeMounts"].append({"name": name, "mountPath": path, "readOnly": True})
        print(f"Read-only: {host} -> {path}")


def _read_hcpre(assets: Path, target: Path, items: tuple) -> None:
    """Read a fixed list via sudo tar. Only the invoking user writes the private copy."""
    allowed = ("kernel/ascend910_93/hc_pre", "kernel/config/ascend910_93/hc_pre.json",
               "custom_transformer_impl/ascendc/hc_pre", "custom_transformer_impl/dynamic/hc_pre.py")
    if set(items) != set(allowed):
        raise ValueError("Unexpected HcPre asset list; refusing privileged read")
    target.mkdir(parents=True, exist_ok=True)
    print(f"Reading four HcPre artifacts from {assets} via sudo tar", flush=True)
    with tempfile.TemporaryFile(dir=target) as stream:
        subprocess.run(["sudo", "tar", "-cf", "-", "-C", str(assets), "--", *allowed],
                       stdout=stream, check=True)
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:") as archive:
            for member in archive:
                relative = Path(member.name)
                if (".." in relative.parts or relative.is_absolute()
                        or not any(Path(root) == relative or Path(root) in relative.parents for root in allowed)):
                    raise ValueError(f"Unexpected archive path {relative}")
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f"Expected regular HcPre file: {relative}")
                dest = target / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
    for name in allowed:
        if not (target / name).exists():
            raise FileNotFoundError(target / name)


def stage(source: Path, target: Path, sudo_hcpre: bool = False) -> None:
    """Copy Python patches, Engram assets and required HcPre artifacts."""
    launcher = (source / "validate.py").read_text(encoding="utf-8")
    tree = ast.parse(launcher)
    assignments = {node.targets[0].id: node.value for node in tree.body if isinstance(node, ast.Assign)
                   and isinstance(node.targets[0], ast.Name)}
    stage_expr = assignments["STAGE"]
    if not (isinstance(stage_expr, ast.BinOp) and isinstance(stage_expr.op, ast.Div)
            and isinstance(stage_expr.left, ast.Name) and stage_expr.left.id == "ROOT"):
        raise ValueError("Unknown validation STAGE layout")
    hcpre = Path(ast.literal_eval(stage_expr.right))
    items = tuple(ast.literal_eval(assignments["ITEMS"]))
    paths = [] if sudo_hcpre else [hcpre / item for item in items]
    experiment = Path("experiments/dsv41_tiny")
    paths += [file.relative_to(source) for file in (source / experiment).glob("*.py")]
    assets = experiment / "engram_assets.json"
    paths.append(assets)
    for required in [experiment / "patch_topk_softplus_sqrt.py", experiment / "sitecustomize.py", assets]:
        if not (source / required).is_file():
            raise FileNotFoundError(source / required)
    json.loads((source / assets).read_text(encoding="utf-8"))
    target.mkdir()
    if sudo_hcpre:
        if not re.fullmatch(r"tmp/hcpre-fixed\.[\w-]+/vendors/custom_transformer/op_impl/ai_core/tbe",
                            hcpre.as_posix()):
            raise ValueError("Unexpected HcPre stage path")
        _read_hcpre(source / hcpre, target / hcpre, items)
    for relative in paths:
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unexpected asset path {relative}")
        src, dst = source / relative, target / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copyfile(src, dst)
    (target / "validate.py").write_text(launcher, encoding="utf-8")
    # Keep the trusted local worker's source check and close-order patch for both entry points.
    entry = 'selected / "scripts/train_rl.py"'
    if launcher.count(entry) != 1:
        raise ValueError("Unrecognized validate.py worker entry")
    reload_code = launcher.replace(entry, 'selected / "tests/st/_deepseek_v41_reload.py"')
    (target / "reload.py").write_text(reload_code, encoding="utf-8")


def prepare(template: Path, name: str, repo: Path, model_root: Optional[Path] = None,
            dataset_root: Optional[Path] = None, sudo_hcpre: bool = False) -> Path:
    """Publish an isolated runtime without copying the shared model or dataset."""
    job = json.loads(template.read_text(encoding="utf-8"))
    source = configure(job, name, repo)
    if sudo_hcpre and source != template.resolve().parent.parent:
        raise ValueError("Expected the job template under the original runtime's configs directory")
    mount_assets(job, model_root or repo.parent / "model", dataset_root or repo.parent / "dataset")
    output = repo / "output"
    if output.is_symlink() or (output / "a3-shared").is_symlink():
        raise ValueError("Output must stay inside this checkout")
    output.mkdir(exist_ok=True)
    final = output / "a3-shared"
    if final.exists():
        raise FileExistsError(f"Already prepared: {final}. Reuse the existing manifest.")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp) / "a3"
        work.mkdir()
        stage(source, work / "runtime", sudo_hcpre)
        (work / "job.json").write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
        work.rename(final)
    return final / "job.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--sudo-hcpre", action="store_true", help="Use sudo tar only to read the four HcPre assets")
    args = parser.parse_args()
    print(prepare(args.template, args.name, Path(__file__).resolve().parents[1],
                  args.model_root, args.dataset_root, args.sudo_hcpre))
