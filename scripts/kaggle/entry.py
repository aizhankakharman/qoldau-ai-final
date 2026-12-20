"""Kaggle kernel entry point (runs on one NVIDIA T4).

Unpacks the repository snapshot uploaded as a private Kaggle dataset, installs
the pinned GPU requirements, runs every command of plan.txt in order (a failed
command is logged and the next one still runs), and copies experiments/ and the
adapters trained in this run (adapters.tar.gz) to /kaggle/working so `kaggle kernels output`
can download them. The repository itself is unpacked outside /kaggle/working, so attached
adapters (KERNEL_SOURCES, see attach_adapters.py) are not saved again as output.
"""
import glob
import json
import os
import re
import sys
import shutil
import subprocess
import tarfile
import time

WORK = "/kaggle/working"
REPO = "/tmp/qoldau/repo"

archive = glob.glob("/kaggle/input/**/repo_snapshot.bin", recursive=True)[0]
os.makedirs(REPO, exist_ok=True)
with tarfile.open(archive, "r:gz") as tf:
    tf.extractall(REPO)
os.chdir(REPO)
os.makedirs("experiments/predictions", exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "scripts", "kaggle"))
from attach_adapters import attach  # noqa: E402

# adapters from attached kernel outputs: every one the plan loads must be there, trained at the pinned commit
plan = open("plan.txt").read()
attached = attach(REPO)
manifest = {run: {"source": a["source"], "sha256": a["signature"], "run_meta": a["meta"]}
            for run, a in attached.items()}
with open("experiments/attached_adapters.json", "w") as f:
    json.dump(manifest, f, indent=1)
print("attached adapters:\n" + json.dumps(manifest, indent=1), flush=True)
commands = [l.strip() for l in plan.splitlines() if l.strip() and not l.lstrip().startswith("#")]
loading = [c for c in commands if "--load-adapter" in c]
required = sorted({m.group(1) for c in loading
                   for m in [re.search(r"--load-adapter\s+outputs/([^/\s]+)/adapter(?:\s|$)", c)] if m})
if len(loading) != sum(bool(re.search(r"--load-adapter\s+outputs/[^/\s]+/adapter(?:\s|$)", c)) for c in loading):
    sys.exit("plan.txt: write every adapter as '--load-adapter outputs/<run>/adapter' so it can be checked")
# commits the adapters must have been trained at (one line per training commit; run_meta git = <commit>-<plan hash>)
pins = set(re.findall(r"^#\s*require-adapter-git:\s*(\S+)", plan, re.M))
if required and not pins:
    sys.exit("plan.txt loads adapters: add a line '# require-adapter-git: <commit of the training runs>'")
for run in required:
    if run not in attached:
        sys.exit(f"adapter {run} needed by plan.txt is not among the attached ones: {sorted(attached)}")
    git = attached[run]["meta"]["git"]
    if git.split("-")[0] not in pins:
        sys.exit(f"adapter {run} was trained at {git}, plan.txt requires one of {sorted(pins)}")
print(f"required adapters attached, trained at {sorted(pins)}: {required}", flush=True)
EXPECTED = "__EXPECTED_COMMIT__"  # filled in by push_run.sh
got = open("GIT_COMMIT").read().strip()
if not EXPECTED.startswith("__") and got != EXPECTED:
    sys.exit(f"stale dataset: snapshot is {got}, expected {EXPECTED}; rerun later")

subprocess.run("nvidia-smi", shell=True)
subprocess.run("pip install -q -r requirements-gpu.txt", shell=True, check=True)
subprocess.run("pip freeze > experiments/pip_freeze_kaggle.txt", shell=True)

env = dict(os.environ, PYTHONUNBUFFERED="1", GIT_COMMIT=open("GIT_COMMIT").read().strip(),
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
with open("experiments/kaggle_log.txt", "a") as log:
    log.write("\nattached adapters: " + json.dumps(manifest) + "\n")
    for cmd in [l.strip() for l in open("plan.txt") if l.strip() and not l.startswith("#")]:
        log.write(f"\n$ {cmd}\n")
        log.flush()
        print(f"{time.strftime('%H:%M:%S')} START {cmd}", flush=True)  # progress in `kaggle kernels logs`
        p = subprocess.run(cmd, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        log.write(f"[exit {p.returncode}]\n")
        log.flush()
        print(f"{time.strftime('%H:%M:%S')} exit {p.returncode}", flush=True)

shutil.copytree("experiments", f"{WORK}/experiments", dirs_exist_ok=True)
trained = sorted(d for d in os.listdir("outputs") if not os.path.islink(os.path.join("outputs", d))) \
    if os.path.isdir("outputs") else []
if trained:  # only adapters trained in this run; attached ones are symlinks and stay where they are
    with tarfile.open(f"{WORK}/adapters.tar.gz", "w:gz") as tf:
        for d in trained:
            tf.add(os.path.join("outputs", d), arcname=d)
