"""Adapters trained by earlier Kaggle runs, attached to this kernel as kernel sources
(push_run.sh KERNEL_SOURCES="<owner>/<kernel> ..."), are made available under outputs/<run>/adapter:
the paths the plans pass to --load-adapter. The weights stay on Kaggle (no laptop round trip), and
run_experiment.py still checks each adapter's directory name, config and run_meta.json.

A source's output holds the adapter folders (repo/outputs/<run>/adapter/...), adapters.tar.gz
(members <run>/adapter/... or ./<run>/adapter/...), or both. Tarballs are unpacked outside the
repository (stage dir) and every attached run is a symlink in outputs/, so entry.py can tell
attached runs from runs trained in this kernel. The same run found twice must be identical
(sha256 of every file), otherwise this stops: a silent pick could spend the one-shot
test run on the wrong weights. Which source each run came from is returned for the log.
"""
import glob
import hashlib
import json
import os
import tarfile


def signature(adapter_dir: str) -> dict:
    """sha256 of every regular file of the adapter, by relative path."""
    out = {}
    for dirpath, _, files in os.walk(adapter_dir):
        for name in files:
            path = os.path.join(dirpath, name)
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            out[os.path.relpath(path, adapter_dir)] = h.hexdigest()
    return dict(sorted(out.items()))


def make_read_only(path: str):
    """Unpacked copies are read-only, like /kaggle/input: training into an attached run fails loudly."""
    for dirpath, dirs, files in os.walk(path):
        for name in files:
            os.chmod(os.path.join(dirpath, name), 0o444)
    for dirpath, dirs, _ in os.walk(path, topdown=False):
        os.chmod(dirpath, 0o555)


def attach(repo: str, root: str = "/kaggle/input", stage: str = "/tmp/qoldau/attached") -> dict:
    out = os.path.join(repo, "outputs")
    os.makedirs(out, exist_ok=True)
    found: dict[str, dict] = {}

    def add(run: str, run_dir: str, source: str):
        adapter = os.path.join(run_dir, "adapter")
        sig = signature(adapter)
        if run in found:
            if found[run]["signature"] != sig:
                raise SystemExit(f"attach: {run} differs between {found[run]['source']} and {source}")
            return
        dest = os.path.join(out, run)
        if os.path.lexists(dest):
            raise SystemExit(f"attach: outputs/{run} is already in the snapshot and also attached from {source}")
        os.symlink(run_dir, dest)
        with open(os.path.join(adapter, "run_meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        found[run] = {"source": source, "signature": sig, "meta": meta}

    for meta_path in sorted(glob.glob(f"{root}/**/outputs/*/adapter/run_meta.json", recursive=True)):
        run_dir = os.path.dirname(os.path.dirname(meta_path))
        add(os.path.basename(run_dir), run_dir, run_dir)
    for i, tgz in enumerate(sorted(glob.glob(f"{root}/**/adapters.tar.gz", recursive=True))):
        dest_root = os.path.join(stage, str(i))
        members = []
        with tarfile.open(tgz, "r:gz") as tf:
            for m in tf.getmembers():
                name = m.name[2:] if m.name.startswith("./") else m.name
                parts = name.split("/")
                if len(parts) < 3 or parts[1] != "adapter":  # only <run>/adapter/<file>
                    continue
                if not m.isfile():
                    if not m.isdir():
                        print(f"attach: skipping non-file member {m.name} in {tgz}", flush=True)
                    continue
                m.name = name
                members.append(m)
            tf.extractall(dest_root, members=members, filter="data")
        for run in sorted({m.name.split("/")[0] for m in members}):
            if os.path.exists(os.path.join(dest_root, run, "adapter", "run_meta.json")):
                make_read_only(os.path.join(dest_root, run))
                add(run, os.path.join(dest_root, run), f"{tgz}:{run}")
            else:
                print(f"attach: {tgz}: {run}/adapter has no run_meta.json, not attached", flush=True)
    return found
