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
"""Run a synchronous V4.1 experiment inside the prepared A3 container.

python -S /repo/scripts/validate_parallel.py 2 --train-tp 2 --rollout-tp 4 --background
python -S /repo/scripts/validate_parallel.py log
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import socket
import subprocess
import sys
import tempfile
import time


REPO = Path("/repo")
ROOT = Path("/home/rl")
RESULTS = ROOT / "results/validation"
SCRIPT = Path(__file__).resolve()


def configure(config: dict, args: argparse.Namespace, run: Path) -> None:
    """Keep the global prompt count fixed across eight-device meshes."""
    tp, rtp = args.train_tp, args.rollout_tp
    dp, rdp = 8 // tp, 8 // rtp
    ep = args.ep if args.ep is not None else (4 if tp > 1 else 1)
    if args.prompts < 1 or args.prompts % dp:
        raise ValueError(f"--prompts must be a positive multiple of training DP={dp}")
    local = args.prompts // dp
    model = str(ROOT / "models/DeepSeek/DeepSeek-V41-tiny-4L-4E")
    data = ROOT / "datasets/gsm8k-6400-500"
    config["model"].update(weights_path=model + "-hf", tokenizer_path=model + "-hf")
    config["data"].update(train_path=str(data / "train.parquet"), test_path=str(data / "test.parquet"))
    rollout = config["rollout"]
    rollout["vllm"].update(model_path=model + "-vllm", port=19501, data_parallel_size=rdp, tensor_parallel_size=rtp)
    train = config["train"]
    if args.no_collect_log_probs:
        if train.get("old_log_prob_source") != "actor":
            raise ValueError("--no-collect-log-probs requires train.old_log_prob_source=actor")
        rollout["collect_log_probs"] = False
    train.update(max_steps=int(args.steps), prompt_batch_size=local,
                 response_mini_batch_size=local * rollout["num_return_sequences"])
    train["accelerator"].update(tp=tp, dp_shard=dp, ep=ep, edp_shard=8 // ep if ep > 1 else 1)
    train["checkpoint"].update(output_dir=str(run / "checkpoints"), save_steps=0, save_final=False)
    config["evaluation"]["enabled"] = False
    config["logging"]["log_samples"] = 0
    config["logging"]["wandb"]["directory"] = str(run / "wandb")
    print(f"[V41] train DP{dp} TP{tp} EP{ep}, rollout DP{rdp} TP{rtp}, prompts={args.prompts}", flush=True)
    print(f"[V41] collect_log_probs={rollout.get('collect_log_probs', True)} "
          f"old_log_prob_source={train.get('old_log_prob_source', 'rollout')}", flush=True)


def _write_config(args: argparse.Namespace, run: Path) -> None:
    # This subprocess runs with site packages enabled, unlike the -S control process.
    import yaml
    from hyper_rl.config.deepseek_v41 import validate_v41_parallel

    template = REPO / "examples/gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml"
    config = yaml.safe_load(template.read_text())
    configure(config, args, run)
    (run / "train.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    validate_v41_parallel(config, config["model"]["weights_path"])
    assets = ROOT / "experiments/dsv41_tiny/engram_assets.json"
    json.loads(assets.read_text(encoding="utf-8"))
    print("[V41] preflight passed", flush=True)


def _cann_pythonpath() -> str:
    """Recover CANN paths discarded by the legacy launcher's PYTHONPATH assignment."""
    paths = subprocess.check_output(
        ["bash", "-c", 'source /usr/local/Ascend/cann/set_env.sh >/dev/null && printf "%s" "$PYTHONPATH"'],
        env=dict(os.environ, PYTHONPATH=""), text=True,
    )
    return os.pathsep.join(path for path in paths.split(os.pathsep) if path)


@contextmanager
def _private_packages(parent: Path):
    """Keep compiler include paths stable under the existing exclusive validation lock."""
    private = parent / "a3-packages"
    private.mkdir(mode=0o700)
    try:
        yield str(private)
    finally:
        shutil.rmtree(private)


def _launch(args: argparse.Namespace, run: Path, lock: int) -> int:
    os.chdir(REPO)
    runtime = runpy.run_path(str(ROOT / "validate.py"))
    env = runtime["runtime_environment"](REPO)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", PIP_NO_INDEX="1")
    probe = dict(env, PYTHONPATH=str(REPO))
    subprocess.run([sys.executable, str(SCRIPT), "_config", str(run), *sys.argv[3:]], env=probe, check=True)
    if args.preflight:
        return 0
    if not args.prepare_ops:
        for port in (62599, 19501):
            for attempt in range(31):
                try:
                    with socket.socket() as sock:
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                        sock.bind(("127.0.0.1", port))
                    break
                except OSError:
                    if attempt == 30:
                        raise
                    time.sleep(1)
    fingerprint = runtime["source_fingerprint"](REPO)
    worker = ROOT / ("reload.py" if args.reload else "validate.py")
    command = [sys.executable, "-u", "-m", "torch.distributed.run", "--nnodes=1", "--nproc_per_node=8",
               "--master_addr=127.0.0.1", "--master_port=62599", str(worker), "_worker", str(REPO),
               str(run / "train.yaml")]
    helper = str(REPO / "scripts/a3_runtime.py")
    cache = run.parent / "torch_extensions"
    if cache.is_symlink():
        raise ValueError("Extension cache must stay inside the validation directory")
    cache.mkdir(mode=0o700, exist_ok=True)
    env["TORCH_EXTENSIONS_DIR"] = str(cache)
    with _private_packages(run.parent) as private:
        subprocess.run([sys.executable, helper, "stage", private], env=probe, check=True)
        paths = (private, env["PYTHONPATH"], _cann_pythonpath())
        env["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
        env["XDG_CACHE_HOME"] = str(Path(private) / "cache")
        mode = "prepare" if args.prepare_ops else "verify"
        subprocess.run([sys.executable, helper, mode, private], env=env, check=True)
        if args.prepare_ops:
            return 0
        (run / "launch.json").write_text(json.dumps({"command": command, "source_sha256": fingerprint}, indent=2))
        return subprocess.call(command, env=env, pass_fds=(lock,))


def _case_result(log: Path, code: int, steps: int, reload_only: bool) -> dict:
    """Require per-step publications or all eight unchanged-policy comparisons."""
    seen = set()
    warnings = 0
    error = ""
    pattern = r"\[V41\] rank=(\d+) reload=0->1 " if reload_only else r"\[V41\] step=(\d+) published=\1 "
    with log.open(errors="replace") as stream:
        for line in stream:
            # Concurrent ranks can write several complete markers on one line.
            for match in re.finditer(pattern, line):
                seen.add(int(match[1]))
            warnings += line.count("Failed to load weights")
            if not error and re.search(r"\w+Error:|JSON compliant: nan|[=:] ?[-+]?(?:nan|inf)\b", line, re.I):
                error = line.strip()[:240]
    expected = set(range(8)) if reload_only else set(range(1, steps + 1))
    ok = code == 0 and seen == expected and not error
    return dict(ok=ok, exit_code=code, missing=sorted(expected - seen), weight_warnings=warnings, error=error)


def _matrix(run: Path, args: argparse.Namespace, lock: int) -> int:
    """Run isolated cases serially while retaining the parent validation lock and shared extension cache."""
    cases = {}
    for mode in ("train", "reload"):
        for tp in (1, 2, 4, 8):
            for rtp in (1, 2, 4, 8):
                name = f"{mode}-t{8 // tp}x{tp}-r{8 // rtp}x{rtp}"
                case = run.with_name(f"{run.name}-{name}")
                case.mkdir()
                log = case / "train.log"
                print(f"[{len(cases) + 1}/32] {name} log={log}", flush=True)
                command = [sys.executable, "-S", "-u", str(SCRIPT), "_run", str(case), str(args.steps),
                           "--train-tp", str(tp), "--rollout-tp", str(rtp), "--prompts", str(args.prompts)]
                if mode == "reload":
                    command.append("--reload")
                elif args.no_collect_log_probs:
                    command.append("--no-collect-log-probs")
                with log.open("w") as stream:
                    code = subprocess.call(command, stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock,))
                result = _case_result(log, code, args.steps, mode == "reload")
                cases[name] = result
                (run / "matrix.json").write_text(json.dumps(cases, indent=2))
                print(f"{name} {json.dumps(result)}", flush=True)
    passed = sum(case["ok"] for case in cases.values())
    print(f"[V41] completed={len(cases)} passed={passed} failed={len(cases) - passed}", flush=True)
    return int(passed != len(cases))


def _run(run: Path, args: argparse.Namespace) -> int:
    lock = int(os.environ["A3_LOCK_FD"])
    status = 1
    try:
        status = _matrix(run, args, lock) if args.matrix else _launch(args, run, lock)
        return status
    finally:
        (run / "result.json").write_text(json.dumps({"exit_code": status}))
        print(f"TRAIN_EXIT_CODE={status}", flush=True)


def _start(args: argparse.Namespace) -> int:
    # Linux-only file locking is needed only for container launches.
    import fcntl

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "validation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Validation already running. Use the log command.")
        run = Path(tempfile.mkdtemp(prefix="parallel-", dir=RESULTS))
        log = run / "train.log"
        with log.open("w") as stream:
            process = subprocess.Popen(
                [sys.executable, "-S", "-u", str(SCRIPT), "_run", str(run), *sys.argv[1:]],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=args.background,
                env=dict(os.environ, A3_LOCK_FD=str(lock.fileno())), pass_fds=(lock.fileno(),),
            )
        (RESULTS / "latest-log.txt").write_text(str(log))
        print(f"PID={process.pid} log={log}", flush=True)
        if args.background:
            return 0
        status = process.wait()
        print(log.read_text(errors="replace"))
        return status


def main() -> int:
    """Select log viewing, configuration checks, or the isolated torchrun worker."""
    if sys.argv[1:] == ["log"]:
        return subprocess.call(["tail", "-n", "80", "-f", (RESULTS / "latest-log.txt").read_text().strip()])
    internal = sys.argv[1:2] in (["_config"], ["_run"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", type=int, nargs="?", default=2)
    for flag in ("train-tp", "rollout-tp", "ep"):
        parser.add_argument("--" + flag, type=int, choices=(1, 2, 4, 8), default=None if flag == "ep" else 1)
    parser.add_argument("--prompts", type=int, default=8)
    parser.add_argument("--no-collect-log-probs", action="store_true",
                        help="Skip vLLM token logprobs for an actor-scored pipeline comparison only.")
    parser.add_argument("--background", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--matrix", action="store_true",
                      help="Run 16 training meshes followed by 16 greedy reload comparisons on eight NPUs.")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--prepare-ops", action="store_true",
                      help="Build the seven observed V4.1 CANN extensions once without launching training.")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args(sys.argv[3:] if internal else sys.argv[1:])
    if args.steps < 1:
        parser.error("steps must be positive")
    if args.matrix and (args.ep is not None or args.train_tp != 1 or args.rollout_tp != 1 or args.prompts % 8
                        or args.prompts < 8):
        parser.error("--matrix selects TP and EP automatically and requires --prompts to be a positive multiple of 8")
    if not internal:
        return _start(args)
    if sys.argv[1] == "_config":
        _write_config(args, Path(sys.argv[2]))
        return 0
    return _run(Path(sys.argv[2]), args)


if __name__ == "__main__":
    sys.exit(main())
