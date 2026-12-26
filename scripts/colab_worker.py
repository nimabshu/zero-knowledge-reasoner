"""2-Way GitHub GPU Worker for Google Colab (`scripts/colab_worker.py`).

Designed to work cleanly from desktop OR mobile (e.g. iPhone Safari/Chrome where
Colab's Secrets sidebar is hidden) using an in-RAM `GH_TOKEN` read via `getpass.getpass()`.

Security guarantees:
  - `GH_TOKEN` is NEVER written to `.git/config`, the notebook, or any committed file.
  - Authentication uses a `chmod 700` `/tmp/zkr_git_askpass.sh` script reading `$GH_TOKEN` from RAM.
  - Any accidental occurrence of `$GH_TOKEN` is scrubbed before writing `colab_jobs/logs/*.log`.
  - Checkpoints (`*.pt`, `*.bin`, `*.safetensors`) are explicitly unstaged before every commit.

Workflow:
  1. On startup, detects GPU + VRAM, writes `colab_jobs/worker_status.json`, and pushes it.
  2. Polls `colab_jobs/pending/*.json` every `--poll` seconds.
  3. Runs each job's command, streams live output to Colab + log file, moves manifest to
     `colab_jobs/done/`, and commits & pushes JSON results + logs back to the branch.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone


def _setup_git_env(repo_url: str) -> dict:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    token = env.get("GH_TOKEN", "").strip()
    if token:
        askpass = "/tmp/zkr_git_askpass.sh"
        with open(askpass, "w") as f:
            f.write(
                "#!/bin/sh\n"
                'case "$1" in\n'
                '  *Username*) echo "x-access-token" ;;\n'
                '  *Password*) printf "%s\\n" "$GH_TOKEN" ;;\n'
                "esac\n"
            )
        os.chmod(askpass, stat.S_IRWXU)
        env["GIT_ASKPASS"] = askpass
        # Keep origin URL clean (no embedded token in .git/config!)
        subprocess.run(["git", "remote", "set-url", "origin", repo_url], check=False, env=env)
    subprocess.run(["git", "config", "user.name", "Colab GPU Worker"], check=False, env=env)
    subprocess.run(["git", "config", "user.email", "colab-worker@users.noreply.github.com"], check=False, env=env)
    return env


def _scrub(text: str, token: str) -> str:
    if token and token in text:
        return text.replace(token, "[REDACTED]")
    return text


def _sh(cmd: str, check: bool = False, env=None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, check=check, env=env, text=True)


def _git_sync(branch: str, env: dict) -> None:
    _sh(f"git fetch origin {branch} && git checkout {branch} && git pull --rebase origin {branch}", env=env)


def _gpu_info() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "cuda": True,
                "gpu_name": props.name,
                "vram_gb": round(props.total_memory / (1024 ** 3), 2),
                "torch_version": torch.__version__,
            }
        return {"cuda": False, "gpu_name": "CPU", "vram_gb": 0.0, "torch_version": torch.__version__}
    except Exception as e:
        return {"cuda": False, "gpu_name": f"unknown ({e})", "vram_gb": 0.0}


def _publish_status(branch: str, state: str, env: dict, job_id: str = "") -> None:
    os.makedirs("colab_jobs", exist_ok=True)
    status = {
        "state": state,
        "current_job": job_id,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        **_gpu_info(),
    }
    path = "colab_jobs/worker_status.json"
    with open(path, "w") as f:
        json.dump(status, f, indent=2)
    _sh(f'git add "{path}"', env=env)
    _sh(f'git commit -m "colab-gpu: worker {state} ({status["gpu_name"]})"', env=env)
    _sh(f"git pull --rebase origin {branch} && git push origin {branch}", env=env)


def _run_job(job_path: str, branch: str, env: dict) -> None:
    with open(job_path) as f:
        job = json.load(f)
    job_id = job.get("job_id") or os.path.splitext(os.path.basename(job_path))[0]
    cmd = job["cmd"]
    token = env.get("GH_TOKEN", "").strip()

    os.makedirs("colab_jobs/done", exist_ok=True)
    os.makedirs("colab_jobs/logs", exist_ok=True)
    log_path = f"colab_jobs/logs/{job_id}.log"

    print(f"\n[colab_worker] === STARTING JOB {job_id} ===", flush=True)
    print(f"[colab_worker] CMD: {cmd}", flush=True)
    t0 = time.time()

    with open(log_path, "w") as lf:
        lf.write(f"job_id: {job_id}\nstarted_utc: {datetime.now(timezone.utc).isoformat()}\ncmd: {cmd}\n\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = _scrub(line, token)
            sys.stdout.write(clean)
            sys.stdout.flush()
            lf.write(clean)
            lf.flush()
        rc = proc.wait()

    elapsed = round(time.time() - t0, 1)
    done_path = f"colab_jobs/done/{job_id}.json"
    job["status"] = "ok" if rc == 0 else f"error:{rc}"
    job["returncode"] = rc
    job["elapsed_seconds"] = elapsed
    job["finished_utc"] = datetime.now(timezone.utc).isoformat()
    job["log_path"] = log_path
    with open(done_path, "w") as f:
        json.dump(job, f, indent=2)
    if os.path.exists(job_path):
        os.remove(job_path)

    # Sync before commit in case coordinator pushed another job while we ran
    _sh(f"git add -u colab_jobs/pending", env=env)
    _sh(f'git add "{done_path}" "{log_path}"', env=env)
    for rp in job.get("result_paths", []):
        if os.path.exists(rp):
            _sh(f'git add "{rp}"', env=env)
    # Never push weights/checkpoints to git!
    _sh("git reset -- '*.pt' '*.bin' '*.safetensors' 'checkpoints/*' 2>/dev/null || true", env=env)
    _sh(f'git commit -m "colab-gpu: finish {job_id} ({job["status"]}, {elapsed}s)"', env=env)
    _sh(f"git pull --rebase origin {branch} && git push origin {branch}", env=env)
    print(f"[colab_worker] === FINISHED JOB {job_id} ({job['status']} in {elapsed}s) ===\n", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default="claude/kfr-track")
    ap.add_argument("--repo", default="https://github.com/nimabshu/zero-knowledge-reasoner.git")
    ap.add_argument("--poll", type=int, default=12, help="seconds between git polls")
    ap.add_argument("--once", action="store_true", help="process pending jobs once and exit")
    args = ap.parse_args()

    env = _setup_git_env(args.repo)
    info = _gpu_info()
    print(f"[colab_worker] Online on {info['gpu_name']} ({info['vram_gb']} GB) | branch={args.branch}", flush=True)
    _git_sync(args.branch, env)
    _publish_status(args.branch, "ready", env)

    while True:
        _git_sync(args.branch, env)
        pending = sorted(glob.glob("colab_jobs/pending/*.json"))
        if pending:
            for jp in pending:
                _run_job(jp, args.branch, env)
            _publish_status(args.branch, "ready", env)
        if args.once:
            break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
