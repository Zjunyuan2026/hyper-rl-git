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
"""Check host-side isolation and eight-device container launch parameters on CPU."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from hyper_rl.config.loader import load_config
from scripts import prepare_a3, validate_parallel


def _template(source: Path) -> dict:
    mounts, volumes = [], []
    for index, path in enumerate(sorted(prepare_a3.SYSTEM | {"/dev/shm", "/repo", "/home/rl"})):
        name = str(index)
        mounts.append(dict(name=name, mountPath=path, readOnly=path != "/home/rl"))
        host = str(source) if path == "/home/rl" else path
        volumes.append(dict(name=name, emptyDir={}) if path == "/dev/shm" else
                       dict(name=name, hostPath={"path": host}))
    container = dict(volumeMounts=mounts, image="local-test")
    pod = dict(containers=[container], volumes=volumes)
    master = dict(replicas=1, template={"spec": pod})
    return dict(kind="AscendJob", metadata={"name": "original"}, spec={"replicaSpecs": {"Master": master}})


class TestA3Launcher(unittest.TestCase):
    """Verify mount replacement, rejected inputs and prompt counts."""

    def test_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            source = repo.parent / "assets"
            job = _template(source)
            self.assertEqual(prepare_a3.configure(job, "parallel", repo), source)
            pod = job["spec"]["replicaSpecs"]["Master"]["template"]["spec"]
            volumes = {v["name"]: v for v in pod["volumes"]}
            mounts = {m["mountPath"]: m for m in pod["containers"][0]["volumeMounts"]}
            for target, host in (("/repo", repo), ("/home/rl", repo / "output/a3/runtime")):
                mount = mounts[target]
                self.assertEqual(volumes[mount["name"]]["hostPath"]["path"], str(host))
                self.assertEqual(mount["readOnly"], target == "/repo")
            self.assertEqual(job["metadata"]["name"], "parallel")

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            template = repo / "template.json"
            job = _template(repo)
            template.write_text(json.dumps(job))
            with self.assertRaisesRegex(ValueError, "distinct"):
                prepare_a3.prepare(template, "original", repo)
            with self.assertRaises(FileNotFoundError):
                prepare_a3.prepare(template, "parallel", repo)
            self.assertFalse((repo / "output/a3").exists())
            self.assertEqual(json.loads(template.read_text()), job)
            job["spec"]["replicaSpecs"]["Master"]["template"]["spec"]["volumes"][0]["hostPath"] = {"path": "/"}
            with self.assertRaises(ValueError):
                prepare_a3.configure(job, "parallel", repo)

    def test_topologies(self):
        for tp, rtp in ((1, 1), (2, 4), (4, 2), (8, 1)):
            with self.subTest(tp=tp, rtp=rtp):
                config = load_config("examples/gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml", [])
                args = argparse.Namespace(train_tp=tp, rollout_tp=rtp, steps=2, prompts=8, ep=None)
                validate_parallel.configure(config, args, Path("run"))
                train = config["train"]
                mesh = train["accelerator"]
                self.assertEqual(mesh["dp_shard"] * tp, 8)
                self.assertEqual(mesh["ep"], 4 if tp > 1 else 1)
                self.assertEqual(config["rollout"]["vllm"]["data_parallel_size"] * rtp, 8)
                self.assertEqual(train["response_mini_batch_size"] * mesh["dp_shard"], 32)

    def test_background_log_and_arguments(self):
        locking = Mock(LOCK_EX=2, LOCK_NB=4)
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", fcntl=locking), \
                patch.object(validate_parallel, "RESULTS", Path(tmp)), \
                patch("sys.argv", ["launcher", "2", "--train-tp", "2", "--rollout-tp", "4", "--background"]), \
                patch("subprocess.Popen") as spawn:
            self.assertEqual(validate_parallel.main(), 0)
            log = Path((Path(tmp) / "latest-log.txt").read_text())
            self.assertTrue(log.is_file())
            command = spawn.call_args.args[0]
            self.assertEqual(command[4:6], ["_run", str(log.parent)])
            self.assertEqual(command[6:], ["2", "--train-tp", "2", "--rollout-tp", "4", "--background"])
            self.assertTrue(spawn.call_args.kwargs["start_new_session"])
            self.assertEqual(spawn.call_args.kwargs["stdout"].name, str(log))
