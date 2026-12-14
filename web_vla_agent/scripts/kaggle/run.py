"""
Run a job on a Kaggle GPU (T4) from your machine.

Pushes a private Kaggle kernel that clones this repo at --ref, installs it
and runs the given commands from web_vla_agent/, then waits and downloads
/kaggle/working/out into --dest.

Requires the Kaggle CLI (`pip install kaggle`, >= 1.8) and an API token
in ~/.kaggle/access_token (or a legacy ~/.kaggle/kaggle.json). Your Kaggle account needs a verified phone number
for GPU and internet access.

Examples (run from web_vla_agent/):
    python scripts/kaggle/run.py smoke --ref qwen3-vl \
        --cmd "python scripts/smoke_backbone.py --out /kaggle/working/out/smoke.json"

    python scripts/kaggle/run.py eval-zeroshot --ref main --cmd \
        "python -m evaluation.evaluate --split test_task --streaming --max-samples 200 \
         --device cuda --output /kaggle/working/out/test_task.json \
         --resume /kaggle/working/out/test_task.jsonl"
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def kaggle_bin() -> str:
    exe = shutil.which("kaggle")
    if exe:
        return exe
    cand = Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle")
    if cand.exists():
        return str(cand)
    raise SystemExit("Kaggle CLI not found: pip install kaggle")


def kaggle(*args, check=True) -> subprocess.CompletedProcess:
    r = subprocess.run([kaggle_bin(), *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if check and r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit(f"kaggle {' '.join(args)} failed")
    return r


def username() -> str:
    """Kaggle username, from KAGGLE_USERNAME, a legacy kaggle.json, or the CLI."""
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    cfg_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    legacy = cfg_dir / "kaggle.json"
    if legacy.exists():
        return json.loads(legacy.read_text())["username"]
    # New-style API tokens (~/.kaggle/access_token or KAGGLE_API_TOKEN):
    # the CLI resolves the account itself.
    out = kaggle("config", "view", check=False).stdout
    for line in out.splitlines():
        key, _, value = line.strip().lstrip("- ").partition(":")
        if key.strip() == "username" and value.strip() not in ("", "None"):
            return value.strip()
    raise SystemExit(
        "Could not find your Kaggle username. Save an API token "
        "(kaggle.com > Settings > API Tokens) to ~/.kaggle/access_token, "
        "or set KAGGLE_USERNAME."
    )


def push(job: str, ref: str, commands: list[str], playwright: bool, kdir: Path,
         inputs: list[str] | None = None) -> str:
    slug = f"web-vla-{job}".lower()
    kernel_id = f"{username()}/{slug}"
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True)
    spec = {"ref": ref, "commands": commands, "playwright": playwright}
    entry = (HERE / "kernel_entry.py").read_text(encoding="utf-8")
    (kdir / "run.py").write_text(f"JOB = {spec!r}\n" + entry, encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(json.dumps({
        "id": kernel_id, "title": slug, "code_file": "run.py",
        "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [], "competition_sources": [],
        # earlier jobs whose outputs this job reads, mounted under /kaggle/input
        "kernel_sources": [f"{username()}/web-vla-{j}".lower() for j in (inputs or [])],
    }, indent=2), encoding="utf-8")
    r = kaggle("kernels", "push", "-p", str(kdir))
    print(r.stdout.strip())
    return kernel_id


def wait(kernel_id: str, poll: int = 60) -> bool:
    t0 = time.time()
    while True:
        st = kaggle("kernels", "status", kernel_id, check=False).stdout.strip()
        print(f"[{(time.time() - t0) / 60:5.1f} min] {st}", flush=True)
        low = st.lower()
        if "complete" in low:
            return True
        if "error" in low or "cancel" in low:
            return False
        time.sleep(poll)


def download(kernel_id: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", kernel_id, "-p", str(dest), "-o", check=False)
    nested = dest / "out"
    if nested.is_dir():
        for f in nested.iterdir():
            target = dest / f.name
            if target.exists():
                shutil.rmtree(target) if target.is_dir() else target.unlink()
            shutil.move(str(f), target)
        nested.rmdir()
    print(f"outputs in {dest}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", help="short job name, e.g. smoke, eval-zeroshot, train-s1")
    ap.add_argument("--ref", default="main", help="git branch / tag / commit to run")
    ap.add_argument("--cmd", action="append", default=[], help="command to run (repeatable)")
    ap.add_argument("--playwright", action="store_true", help="install Chromium for live-browser jobs")
    ap.add_argument("--dest", default=None, help="where to download outputs (default kaggle_runs/<job>)")
    ap.add_argument("--input-job", action="append", default=[],
                    help="mount the outputs of an earlier job (e.g. train-s1) under /kaggle/input")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--download-only", action="store_true")
    args = ap.parse_args()

    dest = Path(args.dest or Path("kaggle_runs") / args.job)
    kernel_id = f"{username()}/web-vla-{args.job}".lower()
    if not args.download_only:
        if not args.cmd:
            raise SystemExit("give at least one --cmd")
        kernel_id = push(args.job, args.ref, args.cmd, args.playwright, dest / "_kernel",
                         inputs=args.input_job)
        if args.no_wait:
            return
        ok = wait(kernel_id)
        print("kernel finished" if ok else "kernel FAILED")
    download(kernel_id, dest)


if __name__ == "__main__":
    main()
