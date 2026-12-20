"""attach_adapters links adapters from attached Kaggle kernel outputs to outputs/<run>/adapter,
from folders or from adapters.tar.gz (either member naming); every attached run is a symlink; the
same run found twice must be identical, otherwise it stops."""

import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "kaggle"))
from attach_adapters import attach  # noqa: E402


def make_adapter(base: Path, run: str, tag: str, weights: bytes = b"w"):
    d = base / run / "adapter"
    d.mkdir(parents=True)
    (d / "run_meta.json").write_text(json.dumps({"run": run, "tag": tag, "git": "b7f7511-abcd1234"}))
    (d / "adapter_config.json").write_text("{}")
    (d / "adapter_model.safetensors").write_bytes(weights)
    (base / run / "checkpoint-100").mkdir()  # not part of the adapter: must not be extracted
    (base / run / "checkpoint-100" / "optimizer.pt").write_bytes(b"x" * 10)


class AttachTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root, self.repo, self.stage = self.tmp / "input", self.tmp / "repo", self.tmp / "stage"

    def tearDown(self):  # unpacked copies are read-only: make them writable again to clean up
        for dirpath, _, _ in os.walk(self.tmp):
            os.chmod(dirpath, 0o755)
        self._tmp.cleanup()

    def tar(self, kernel: str, src: Path, arcname: str):
        (self.root / kernel).mkdir(parents=True)
        with tarfile.open(self.root / kernel / "adapters.tar.gz", "w:gz") as tf:
            tf.add(src, arcname=arcname)

    def test_folders_and_both_tar_layouts(self):
        make_adapter(self.root / "a-runner" / "repo" / "outputs", "lora_r8_q_s1", "same")
        src = self.tmp / "src"
        make_adapter(src / "dotted", "lora_r8_q_s1", "same")  # same run again, identical content: fine
        make_adapter(src / "dotted", "qlora_r8_q_s1", "tar-dotted")
        make_adapter(src / "plain", "qlora_r8_q_s2", "tar-plain")
        self.tar("b-runner", src / "dotted", ".")
        self.tar("c-runner", src / "plain" / "qlora_r8_q_s2", "qlora_r8_q_s2")
        found = attach(str(self.repo), str(self.root), str(self.stage))
        self.assertEqual(sorted(found), ["lora_r8_q_s1", "qlora_r8_q_s1", "qlora_r8_q_s2"])
        self.assertIn("a-runner", found["lora_r8_q_s1"]["source"])  # the folder copy is found first
        for run, tag in [("qlora_r8_q_s1", "tar-dotted"), ("qlora_r8_q_s2", "tar-plain")]:
            link = self.repo / "outputs" / run
            self.assertTrue(os.path.islink(link), run)  # attached == symlink, also from a tarball
            self.assertTrue(os.path.realpath(link).startswith(os.path.realpath(self.stage)))
            self.assertEqual(json.loads((link / "adapter" / "run_meta.json").read_text())["tag"], tag)
            self.assertEqual((link / "adapter").parent.name, run)
            self.assertFalse((link / "checkpoint-100").exists())  # only <run>/adapter/ is unpacked
            with self.assertRaises(PermissionError):  # training into an attached run fails loudly
                (link / "adapter" / "adapter_model.safetensors").write_bytes(b"new")
            self.assertEqual(len(found[run]["signature"]), 3)  # sha256 per file
        self.assertTrue(os.path.islink(self.repo / "outputs" / "lora_r8_q_s1"))

    def test_same_run_with_different_weights_stops(self):
        make_adapter(self.root / "a-runner" / "repo" / "outputs", "lora_r8_q_s1", "same", b"weights A")
        src = self.tmp / "src"
        make_adapter(src, "lora_r8_q_s1", "same", b"weights B")  # same size, same run_meta, other weights
        self.tar("b-runner", src / "lora_r8_q_s1", "lora_r8_q_s1")
        with self.assertRaises(SystemExit):
            attach(str(self.repo), str(self.root), str(self.stage))

    def test_run_already_in_snapshot_stops(self):
        make_adapter(self.root / "a-runner" / "repo" / "outputs", "lora_r8_q_s1", "attached")
        make_adapter(self.repo / "outputs", "lora_r8_q_s1", "shipped")
        with self.assertRaises(SystemExit):
            attach(str(self.repo), str(self.root), str(self.stage))


if __name__ == "__main__":
    unittest.main()
