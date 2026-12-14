"""
Kaggle kernel entry point (runs ON Kaggle, not locally).

scripts/kaggle/run.py copies this file into the kernel folder and prepends a
JOB = {...} line with the git ref and the commands to run. The kernel:
  1. clones the public repo at that ref
  2. installs requirements (keeping Kaggle's preinstalled torch / numpy)
  3. optionally installs Playwright's Chromium
  4. runs each command from web_vla_agent/, logging to /kaggle/working/out
Everything under /kaggle/working/out is downloaded afterwards.
"""
import json
import os
import subprocess
import sys
import time

JOB = globals().get("JOB") or {}
REPO = JOB.get("repo", "https://github.com/simran-kalkeri/web-vla-agent.git")
REF = JOB.get("ref", "main")
COMMANDS = JOB.get("commands", [])
OUT = "/kaggle/working/out"
SRC = "/kaggle/tmp/src"   # outside /kaggle/working so it is not downloaded


def sh(cmd, cwd=None, log=None, check=True):
    print(f"\n$ {cmd}", flush=True)
    t0 = time.time()
    with subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        lines = []
        for line in p.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        code = p.wait()
    if log:
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"$ {cmd}\n{''.join(lines)}\n[exit {code}, {time.time() - t0:.0f}s]\n\n")
    if check and code != 0:
        raise SystemExit(f"command failed ({code}): {cmd}")
    return code


def main():
    os.makedirs(OUT, exist_ok=True)
    setup_log = f"{OUT}/setup.log"
    sh(f"git clone {REPO} {SRC}", log=setup_log)
    sh(f"git checkout {REF}", cwd=SRC, log=setup_log)
    sh("git log -1 --format='%H %s' > " + f"{OUT}/commit.txt", cwd=SRC)
    sh(f"{sys.executable} -m pip install -q -r requirements.txt", cwd=SRC, log=setup_log)
    if JOB.get("playwright"):
        sh(f"{sys.executable} -m playwright install --with-deps chromium", log=setup_log)
    sh("nvidia-smi", log=setup_log, check=False)

    results = []
    work = f"{SRC}/web_vla_agent"
    for i, cmd in enumerate(COMMANDS):
        t0 = time.time()
        code = sh(cmd, cwd=work, log=f"{OUT}/job_{i:02d}.log", check=False)
        results.append({"cmd": cmd, "exit": code, "seconds": round(time.time() - t0)})
        if code != 0 and JOB.get("stop_on_error", True):
            break
    with open(f"{OUT}/job.json", "w") as fh:
        json.dump({"ref": REF, "results": results}, fh, indent=2)
    if any(r["exit"] != 0 for r in results):
        raise SystemExit("one or more commands failed; see out/job_*.log")


main()
