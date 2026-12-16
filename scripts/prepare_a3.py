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
Only output/a3 inside this checkout is created. No cluster operations are performed.
"""
import argparse
import ast
import json
from pathlib import Path
import re
import shutil
import tempfile


SYSTEM = {"/etc/localtime", "/etc/ascend_install.info", "/usr/local/Ascend/driver",
          "/usr/local/dcmi", "/usr/local/bin/npu-smi"}
MODEL = "models/DeepSeek/DeepSeek-V41-tiny-4L-4E"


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
    for path, host in (("/repo", repo), ("/home/rl", repo / "output/a3/runtime")):
        mounts[path]["readOnly"] = path == "/repo"
        volumes[mounts[path]["name"]]["hostPath"] = {"path": str(host), "type": "Directory"}
    container["workingDir"] = "/repo"
    job["metadata"]["name"] = name
    return source


def stage(source: Path, target: Path) -> None:
    """Copy the checkpoints, tokenizer assets, data, Python patches and required HcPre artifacts."""
    launcher = (source / "validate.py").read_text(encoding="utf-8")
    tree = ast.parse(launcher)
    assignments = {node.targets[0].id: node.value for node in tree.body if isinstance(node, ast.Assign)
                   and isinstance(node.targets[0], ast.Name)}
    stage_expr = assignments["STAGE"]
    if not (isinstance(stage_expr, ast.BinOp) and isinstance(stage_expr.op, ast.Div)
            and isinstance(stage_expr.left, ast.Name) and stage_expr.left.id == "ROOT"):
        raise ValueError("Unknown validation STAGE layout")
    hcpre = Path(ast.literal_eval(stage_expr.right))
    paths = [Path(MODEL + suffix) for suffix in ("-hf", "-vllm")]
    if (source / MODEL).is_dir():
        paths.append(Path(MODEL))
    paths += [Path("datasets/gsm8k-6400-500") / (split + ".parquet") for split in ("train", "test")]
    paths += [hcpre / item for item in ast.literal_eval(assignments["ITEMS"])]
    experiment = Path("experiments/dsv41_tiny")
    paths += [file.relative_to(source) for file in (source / experiment).glob("*.py")]
    for required in [experiment / "patch_topk_softplus_sqrt.py", experiment / "sitecustomize.py",
                     paths[0] / "config.json", paths[1] / "config.json"]:
        if not (source / required).is_file():
            raise FileNotFoundError(source / required)
    target.mkdir()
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


def prepare(template: Path, name: str, repo: Path) -> Path:
    """Publish a complete local copy atomically, refusing to overwrite an existing workspace."""
    job = json.loads(template.read_text(encoding="utf-8"))
    source = configure(job, name, repo)
    output = repo / "output"
    if output.is_symlink() or (output / "a3").is_symlink():
        raise ValueError("Output must stay inside this checkout")
    output.mkdir(exist_ok=True)
    final = output / "a3"
    if final.exists():
        raise FileExistsError(f"Already prepared: {final}. Reuse the existing manifest.")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp) / "a3"
        work.mkdir()
        stage(source, work / "runtime")
        (work / "job.json").write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
        work.rename(final)
    return final / "job.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    print(prepare(args.template, args.name, Path(__file__).resolve().parents[1]))
