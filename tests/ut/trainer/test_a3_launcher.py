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
import importlib.metadata
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

from hyper_rl.config.loader import load_config
from scripts import a3_runtime, prepare_a3, validate_parallel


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

    def test_private_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            private = root / "deps"
            engine = Path("vllm/v1/engine/async_llm.py")
            reload_file = Path("vllm/model_executor/model_loader/reload/layerwise.py")
            (root / reload_file).parent.mkdir(parents=True)
            (root / reload_file).write_text(
                "            if info.load_numel_total > 0:  # type: ignore[operator]\n"
                '                logger.warning("%s: Failed to load weights", layer.__class__.__name__)\n'
                "            _place_kernel_tensors(layer, info)\n")
            model = Path("vllm_ascend/models/deepseek_v41/model.py")
            (root / model).parent.mkdir(parents=True)
            (root / model).write_text(
                "class Decoder:\n"
                "    def hc_pre(self, x, hc_fn, hc_scale, hc_base, pre_mix=None):\n"
                "        return torch.ops._C_ascend.npu_hc_pre_v3(x, hc_fn, hc_scale, hc_base, pre_mix)\n")
            header = Path("custom_transformer_impl/ascendc/hc_pre/hc_pre_m_k_split_core.h")
            original = Path("vllm_ascend") / a3_runtime._VENDOR / header
            for path in (root / engine, root / original, root / "stage" / header):
                path.parent.mkdir(parents=True)
                path.write_text("old")
            fixed = "curRowFactor * tilingData->hcMult, curDFactor"
            (root / "stage" / header).write_text(fixed)
            runtime = dict(STAGE=root / "stage", ITEMS=[header.parent], digest=Path.read_bytes,
                           patch_async_shutdown=lambda text: text + "-patched")
            with patch.object(a3_runtime, "_package", side_effect=lambda name: root / name):
                a3_runtime._stage_packages(private, runtime)
            self.assertEqual((root / engine).read_text(), "old")
            self.assertEqual((root / original).read_text(), "old")
            self.assertEqual((private / engine).read_text(), "old-patched")
            self.assertEqual((private / original).read_text(), fixed)
            self.assertNotIn("v41_restored_layer", (root / reload_file).read_text())
            self.assertIn("v41_restored_layer", (private / reload_file).read_text())
            self.assertNotIn("_hc_pre_native", (root / model).read_text())
            self.assertIn("_hc_pre_native", (private / model).read_text())
            with patch.object(importlib.metadata, "entry_points", return_value=()):
                a3_runtime._plugin_metadata(private, Path(__file__).resolve().parents[3])
            dist, = importlib.metadata.distributions(path=[str(private)])
            hook, = dist.entry_points
            self.assertEqual(hook.value, "hyper_rl.rollout.vllm_plugin:install_runtime_hooks")

    @patch("subprocess.check_output", return_value=os.pathsep.join(("cann", "ops", "")))
    def test_launch_without_install(self, cann):
        init = Mock()
        runtime = dict(runtime_environment=lambda _: {"PYTHONPATH": "repo"}, initialize=init,
                       source_fingerprint=lambda _: "digest")
        args = argparse.Namespace(preflight=False, reload=False, prepare_ops=False)
        with tempfile.TemporaryDirectory() as tmp, patch("os.chdir"), patch("socket.socket"), \
                patch("runpy.run_path", return_value=runtime), patch("subprocess.run") as run, \
                patch("subprocess.call", return_value=0) as call:
            first = Path(tmp) / "first"
            first.mkdir()
            self.assertEqual(validate_parallel._launch(args, first, 12), 0)
            init.assert_not_called()
            config, stage, verify = run.call_args_list
            self.assertEqual(config.args[0][2], "_config")
            self.assertEqual(stage.args[0][2], "stage")
            self.assertEqual(verify.args[0][2], "verify")
            private = stage.args[0][-1]
            expected = os.pathsep.join((private, "repo", "cann", "ops"))
            self.assertEqual(cann.call_args.kwargs["env"]["PYTHONPATH"], "")
            self.assertEqual(verify.kwargs["env"]["PYTHONPATH"], expected)
            self.assertEqual(call.call_args.kwargs["env"]["PYTHONPATH"], expected)
            self.assertFalse(Path(private).exists())
            cache = Path(tmp) / "torch_extensions"
            self.assertEqual(call.call_args.kwargs["env"]["TORCH_EXTENSIONS_DIR"], str(cache))
            (cache / "cached.so").touch()
            call.reset_mock()
            args.prepare_ops = True
            second = Path(tmp) / "second"
            second.mkdir()
            self.assertEqual(validate_parallel._launch(args, second, 12), 0)
            self.assertEqual(run.call_args.args[0][-2:], ["prepare", private])
            self.assertEqual(run.call_args.kwargs["env"]["TORCH_EXTENSIONS_DIR"], str(cache))
            self.assertTrue((cache / "cached.so").exists())
            call.assert_not_called()
            args.prepare_ops = False
            run.side_effect = [None, None, RuntimeError("verification failed")]
            with self.assertRaisesRegex(RuntimeError, "verification failed"):
                validate_parallel._launch(args, second, 12)
            call.assert_not_called()
            self.assertFalse(Path(private).exists())

    def test_native_builder_discovery(self):
        class OpBuilder:
            pass

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cann_ops_transformer"
            root.mkdir()
            with self.assertRaisesRegex(RuntimeError, "Cannot find CANN builders"):
                a3_runtime._builders(root, OpBuilder)
            (root / "mhc_post.py").write_text("from builder import OpBuilder")
            module = argparse.Namespace()
            for name in a3_runtime._EXTENSIONS:
                setattr(module, name, type(name, (OpBuilder,), {"name": name}))
            with patch.object(a3_runtime.importlib, "import_module", return_value=module):
                builders = a3_runtime._builders(root, OpBuilder)
            self.assertEqual(set(builders), set(a3_runtime._EXTENSIONS))

    def test_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            source = repo.parent / "assets"
            job = _template(source)
            self.assertEqual(prepare_a3.configure(job, "parallel", repo), source)
            pod = job["spec"]["replicaSpecs"]["Master"]["template"]["spec"]
            volumes = {v["name"]: v for v in pod["volumes"]}
            mounts = {m["mountPath"]: m for m in pod["containers"][0]["volumeMounts"]}
            for target, host in (("/repo", repo), ("/home/rl", repo / "output/a3-shared/runtime")):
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
            self.assertFalse((repo / "output/a3-shared").exists())
            self.assertEqual(json.loads(template.read_text()), job)
            job["spec"]["replicaSpecs"]["Master"]["template"]["spec"]["volumes"][0]["hostPath"] = {"path": "/"}
            with self.assertRaises(ValueError):
                prepare_a3.configure(job, "parallel", repo)

    def test_read_only_shared_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            repo = base / "repo"
            source = base / "original"
            repo.mkdir()
            source.mkdir()
            template = source / "job.json"
            template.write_text(json.dumps(_template(source)))
            models = base / "model/DeepSeek"
            data = base / "dataset/gsm8k-6400-500"
            for suffix in ("-hf", "-vllm"):
                path = models / (prepare_a3.MODEL + suffix)
                path.mkdir(parents=True)
                (path / "config.json").write_text("{}")
            data.mkdir(parents=True)
            for split in ("train", "test"):
                (data / (split + ".parquet")).touch()
            experiment = source / "experiments/dsv41_tiny"
            experiment.mkdir(parents=True)
            for module in ("patch_topk_softplus_sqrt", "sitecustomize"):
                (experiment / (module + ".py")).touch()
            (source / "validate.py").write_text(
                'STAGE = ROOT / "tmp"\nITEMS = ()\nentry = selected / "scripts/train_rl.py"\n')
            with self.assertRaisesRegex(FileNotFoundError, "engram_assets.json"):
                prepare_a3.prepare(template, "parallel", repo)
            (experiment / "engram_assets.json").write_text('{"value": 42}')
            (experiment / "unrelated.json").write_text("{}")
            manifest = prepare_a3.prepare(template, "parallel", repo)
            staged = manifest.parent / "runtime/experiments/dsv41_tiny"
            self.assertEqual((staged / "engram_assets.json").read_text(), '{"value": 42}')
            self.assertFalse((staged / "unrelated.json").exists())
            pod = json.loads(manifest.read_text())["spec"]["replicaSpecs"]["Master"]["template"]["spec"]
            volumes = {v["name"]: v for v in pod["volumes"]}
            mounts = {m["mountPath"]: m for m in pod["containers"][0]["volumeMounts"]}
            for target, host in (("/home/rl/models/DeepSeek", models), ("/home/rl/datasets/gsm8k-6400-500", data)):
                mount = mounts[target]
                self.assertTrue(mount["readOnly"])
                self.assertEqual(volumes[mount["name"]]["hostPath"]["path"], str(host))
            for folder in ("models", "datasets"):
                self.assertFalse((manifest.parent / "runtime" / folder).exists())

    def test_hcpre_read_only_archive(self):
        items = ("kernel/ascend910_93/hc_pre", "kernel/config/ascend910_93/hc_pre.json",
                 "custom_transformer_impl/ascendc/hc_pre", "custom_transformer_impl/dynamic/hc_pre.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = "tmp/hcpre-fixed.test/vendors/custom_transformer/op_impl/ai_core/tbe"
            runtime = root / "runtime"
            target = runtime / stage
            experiment = root / "experiments/dsv41_tiny"
            experiment.mkdir(parents=True)
            (experiment / "engram_assets.json").write_text("{}")
            for module in ("patch_topk_softplus_sqrt", "sitecustomize"):
                (experiment / (module + ".py")).touch()
            (root / "validate.py").write_text(
                f'STAGE = ROOT / "{stage}"\nITEMS = {items!r}\nentry = selected / "scripts/train_rl.py"\n')
            sample = root / "sample"
            sample.write_bytes(b"operator")

            def archive(command, stdout, check):
                self.assertTrue(check)
                self.assertEqual(command, ["sudo", "tar", "-cf", "-", "-C", str(root / stage), "--", *items])
                with tarfile.open(fileobj=stdout, mode="w") as stream:
                    for name in items:
                        stream.add(sample, arcname=name if name.endswith((".json", ".py")) else name + "/op")

            with patch("subprocess.run", side_effect=archive) as run:
                with self.assertRaises(ValueError):
                    prepare_a3._read_hcpre(root, target, ("../other",))
                run.assert_not_called()
                self.assertFalse(target.exists())
                prepare_a3.stage(root, runtime, sudo_hcpre=True)
                run.assert_called_once()
                self.assertEqual((target / items[0] / "op").read_bytes(), b"operator")

    def test_topologies(self):
        for tp, rtp in ((1, 1), (2, 4), (4, 2), (8, 1)):
            with self.subTest(tp=tp, rtp=rtp):
                config = load_config("examples/gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml", [])
                args = argparse.Namespace(train_tp=tp, rollout_tp=rtp, steps=2, prompts=8, ep=None,
                                          no_collect_log_probs=False)
                validate_parallel.configure(config, args, Path("run"))
                self.assertTrue(config["rollout"]["collect_log_probs"])
                train = config["train"]
                mesh = train["accelerator"]
                self.assertEqual(mesh["dp_shard"] * tp, 8)
                self.assertEqual(mesh["ep"], 4 if tp > 1 else 1)
                self.assertEqual(config["rollout"]["vllm"]["data_parallel_size"] * rtp, 8)
                self.assertEqual(train["response_mini_batch_size"] * mesh["dp_shard"], 32)

    def test_actor_only_log_probs(self):
        config = load_config("examples/gsm8k/configs/deepseek_v41_tiny_gsm8k_8npu.yaml", [])
        args = argparse.Namespace(train_tp=1, rollout_tp=2, steps=2, prompts=8, ep=None,
                                  no_collect_log_probs=True)
        validate_parallel.configure(config, args, Path("run"))
        self.assertFalse(config["rollout"]["collect_log_probs"])
        self.assertEqual(config["train"]["old_log_prob_source"], "actor")
        self.assertEqual(config["rollout"]["vllm"]["data_parallel_size"], 4)
        config["train"]["old_log_prob_source"] = "rollout"
        with self.assertRaisesRegex(ValueError, "requires train.old_log_prob_source=actor"):
            validate_parallel.configure(config, args, Path("run"))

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
