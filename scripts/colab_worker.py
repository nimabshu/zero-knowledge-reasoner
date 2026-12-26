"""2-Way GitHub GPU Worker for Google Colab (`scripts/colab_worker.py`).

Designed for desktop OR mobile (e.g. iPhone where Colab's Secrets sidebar is hidden)
using an in-RAM `GH_TOKEN` read via `getpass.getpass()`.

Authentication & Security:
  - Uses `git -c http.https://github.com/.extraHeader="Authorization: Basic <base64>"`
    via `subprocess.run([...], shell=False)` — the same reliable mechanism as GitHub
    `actions/checkout`, with ZERO dependence on `GIT_ASKPASS` or interactive terminals.
  - `GH_TOKEN` is NEVER written to `.git/config`, the notebook, or any committed file.
  - Both raw `$GH_TOKEN` and its base64 encoding are scrubbed from all printed output & logs.
  - Fails LOUDLY with scrubbed `stderr` if `git push` fails (never fails silently!).
  - Checkpoints (`*.pt`, `*.bin`, `*.safetensors`, `checkpoints/*`) are never committed.

Workflow:
  1. On startup, detects GPU + VRAM, writes `colab_jobs/worker_status.json`, and pushes it
     (raising an error immediately if GitHub push authentication fails).
  2. Polls `colab_jobs/pending/*.json` every `--poll` seconds.
  3. Runs each job on GPU, streams live output to Colab + log file, moves manifest to
     `colab_jobs/done/`, and commits & pushes JSON results + logs back to the branch.
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import List, Tuple


class GitAuth:
    def __init__(self, repo_url: str, token: str):
        self.repo_url = repo_url
        self.token = token.strip()
        self.b64 = (
            base64.b64encode(f"x-access-token:{self.token}".encode("utf-8")).decode("ascii")
            if self.token
            else ""
        )
        self.env = os.environ.copy()
        self.env["GIT_TERMINAL_PROMPT"] = "0"
        # Ensure clean origin URL (no embedded tokens) & git commit author identity
        subprocess.run(["git", "remote", "set-url", "origin", self.repo_url], check=False, env=self.env)
        subprocess.run(["git", "config", "user.name", "Colab GPU Worker"], check=False, env=self.env)
        subprocess.run(["git", "config", "user.email", "colab-worker@users.noreply.github.com"], check=False, env=self.env)

    def scrub(self, text: str) -> str:
        if not text:
            return text
        if self.token:
            text = text.replace(self.token, "[REDACTED]")
        if self.b64:
            text = text.replace(self.b64, "[REDACTED_B64]")
        return text

    def git(self, args: List[str], check: bool = True, auth: bool = False) -> Tuple[int, str, str]:
        cmd = ["git"]
        if auth and self.b64:
            cmd += ["-c", f"http.https://github.com/.extraHeader=Authorization: Basic {self.b64}"]
        cmd += args
        proc = subprocess.run(cmd, env=self.env, text=True, capture_output=True)
        out = self.scrub(proc.stdout or "")
        err = self.scrub(proc.stderr or "")
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"git {' '.join(args)} failed (exit {proc.returncode}):\n"
                f"STDOUT: {out.strip()}\nSTDERR: {err.strip()}"
            )
        return proc.returncode, out, err

    def sync(self, branch: str) -> None:
        self.git(["fetch", "origin", branch], check=True, auth=True)
        self.git(["checkout", branch], check=True, auth=False)
        rc, out, err = self.git(["pull", "--rebase", "origin", branch], check=False, auth=True)
        if rc != 0:
            print(f"[colab_worker] WARNING: git pull --rebase failed, aborting rebase & resetting to origin/{branch}:\n{err.strip()}", flush=True)
            self.git(["rebase", "--abort"], check=False, auth=False)
            self.git(["reset", "--hard", f"origin/{branch}"], check=True, auth=False)

    def push_with_retry(self, branch: str, retries: int = 3) -> None:
        if not self.token:
            raise RuntimeError("GH_TOKEN is empty! Cannot push to GitHub. Re-run and enter a valid fine-grained PAT.")
        last_err = ""
        for attempt in range(1, retries + 1):
            self.git(["fetch", "origin", branch], check=True, auth=True)
            rc_rb, _, err_rb = self.git(["rebase", f"origin/{branch}"], check=False, auth=False)
            if rc_rb != 0:
                self.git(["rebase", "--abort"], check=False, auth=False)
                # Fall back to regular merge if rebase hit a minor status conflict
                self.git(["merge", "--no-edit", "-X", "ours", f"origin/{branch}"], check=False, auth=False)
            rc, out, err = self.git(["push", "origin", f"HEAD:{branch}"], check=False, auth=True)
            if rc == 0:
                print(f"[colab_worker] git push OK -> origin/{branch}", flush=True)
                return
            last_err = (out + "\n" + err).strip()
            print(f"[colab_worker] git push attempt {attempt}/{retries} FAILED (exit {rc}):\n{last_err}", flush=True)
            time.sleep(2)
        raise RuntimeError(f"git push to origin/{branch} FAILED after {retries} attempts:\n{last_err}")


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


def _publish_status(ga: GitAuth, branch: str, state: str, job_id: str = "") -> None:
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
    ga.git(["add", path], check=True)
    rc, _, _ = ga.git(["diff", "--cached", "--quiet"], check=False)
    if rc != 0:
        ga.git(["commit", "-m", f"colab-gpu: worker {state} ({status['gpu_name']})"], check=True)
    ga.push_with_retry(branch)


def _run_job(ga: GitAuth, job_path: str, branch: str) -> None:
    with open(job_path) as f:
        job = json.load(f)
    job_id = job.get("job_id") or os.path.splitext(os.path.basename(job_path))[0]
    cmd = job["cmd"]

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
            cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ga.env
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = ga.scrub(line)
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

    ga.git(["add", "-u", "colab_jobs/pending"], check=False)
    ga.git(["add", done_path, log_path], check=True)
    for rp in job.get("result_paths", []):
        if os.path.exists(rp):
            ga.git(["add", rp], check=False)
    # Never push weights/checkpoints to git!
    ga.git(["reset", "--", "*.pt", "*.bin", "*.safetensors", "checkpoints/*"], check=False)
    ga.git(["commit", "-m", f"colab-gpu: finish {job_id} ({job['status']}, {elapsed}s)"], check=False)
    ga.push_with_retry(branch)
    print(f"[colab_worker] === FINISHED JOB {job_id} ({job['status']} in {elapsed}s) ===\n", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default="claude/kfr-track")
    ap.add_argument("--repo", default="https://github.com/nimabshu/zero-knowledge-reasoner.git")
    ap.add_argument("--poll", type=int, default=12, help="seconds between git polls")
    ap.add_argument("--once", action="store_true", help="process pending jobs once and exit")
    args = ap.parse_args()

    token = os.environ.get("GH_TOKEN", "").strip()
    if not token:
        raise SystemExit("ERROR: GH_TOKEN environment variable is missing or empty!")

    ga = GitAuth(args.repo, token)
    info = _gpu_info()
    print(f"[colab_worker] Online on {info['gpu_name']} ({info['vram_gb']} GB) | branch={args.branch}", flush=True)
    ga.sync(args.branch)
    _publish_status(ga, args.branch, "ready")

    while True:
        ga.sync(args.branch)
        pending = sorted(glob.glob("colab_jobs/pending/*.json"))
        if pending:
            for jp in pending:
                _run_job(ga, jp, args.branch)
            _publish_status(ga, args.branch, "ready")
        if args.once:
            break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
