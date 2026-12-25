#!/usr/bin/env python3
"""Dispatch FITTED's Blender validation workflow and download its artifacts.

Authentication:
  - Set GITHUB_TOKEN to a token with Actions read/write permission, or
  - Authenticate GitHub CLI (gh auth login); this script will use gh auth token.

Run from the repository root:
  python3 backend/scripts/run_blender_validation.py
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

OWNER = "eclipse01-oe"
REPO = "Fitted"
BRANCH = "dev"
WORKFLOW = "fitted-blender-validation.yml"
ARTIFACT_NAME = "fitted-xl-shirt-blender-validation"
API = "https://api.github.com"


def get_token() -> str:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        return token.strip()
    gh = shutil.which("gh")
    if gh:
        result = subprocess.run(
            [gh, "auth", "token"], check=False, capture_output=True, text=True
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    raise SystemExit(
        "GitHub authentication is missing. Set GITHUB_TOKEN to a token with "
        "Actions read/write permission, or run 'gh auth login' first."
    )


def request(token: str, method: str, url: str, payload=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": "FITTED-Blender-Validation-Dispatcher",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            data = response.read()
            if not data:
                return response.status, None
            return response.status, json.loads(data.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GitHub API returned HTTP {exc.code}: {detail}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        default="artifacts/blender-validation",
        help="Directory for the downloaded workflow artifact ZIP.",
    )
    parser.add_argument(
        "--timeout-minutes", type=int, default=40,
        help="Maximum time to wait for the workflow (default: 40).",
    )
    parser.add_argument("--poll-seconds", type=int, default=15)
    args = parser.parse_args()

    token = get_token()
    base = f"{API}/repos/{OWNER}/{REPO}"
    workflow_url = f"{base}/actions/workflows/{urllib.parse.quote(WORKFLOW)}"
    status, workflow = request(token, "GET", workflow_url)
    workflow_id = workflow["id"]

    dispatched_at = datetime.now(timezone.utc)
    dispatch_url = f"{workflow_url}/dispatches"
    request(token, "POST", dispatch_url, {"ref": BRANCH})
    print(f"Dispatched {WORKFLOW} on {BRANCH}. Waiting for GitHub Actions...")

    deadline = time.monotonic() + args.timeout_minutes * 60
    run = None
    runs_url = (
        f"{base}/actions/workflows/{workflow_id}/runs?"
        + urllib.parse.urlencode(
            {"branch": BRANCH, "event": "workflow_dispatch", "per_page": 20}
        )
    )

    while time.monotonic() < deadline:
        _, result = request(token, "GET", runs_url)
        candidates = [
            item for item in result.get("workflow_runs", [])
            if item.get("created_at")
            and datetime.fromisoformat(item["created_at"].replace("Z", "+00:00"))
            >= dispatched_at
        ]
        if candidates:
            run = max(candidates, key=lambda item: item["created_at"])
            if run.get("status") == "completed":
                break
        time.sleep(max(5, args.poll_seconds))

    if not run:
        raise RuntimeError("No matching workflow run appeared before the timeout.")
    if run.get("status") != "completed":
        raise RuntimeError(
            f"Workflow did not finish within {args.timeout_minutes} minutes: "
            f"{run.get('html_url')}"
        )

    print(f"Run completed: {run.get('html_url')}")
    print(f"Conclusion: {run.get('conclusion')}")
    _, artifact_result = request(
        token, "GET", f"{base}/actions/runs/{run['id']}/artifacts"
    )
    artifacts = [
        item for item in artifact_result.get("artifacts", [])
        if item.get("name") == ARTIFACT_NAME and not item.get("expired")
    ]
    if not artifacts:
        raise RuntimeError(
            f"Run completed but artifact '{ARTIFACT_NAME}' was not found. "
            "Check the run logs for the upload step."
        )

    artifact = artifacts[0]
    download_url = f"{base}/actions/artifacts/{artifact['id']}/zip"
    req = urllib.request.Request(
        download_url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "FITTED-Blender-Validation-Dispatcher",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            archive = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Artifact download failed (HTTP {exc.code}): {detail}") from exc

    output_dir = Path(args.artifact_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"fitted-blender-run-{run['id']}.zip"
    output_path.write_bytes(archive)
    print(f"Artifact saved to: {output_path.resolve()}")
    if run.get("conclusion") != "success":
        print("WARNING: workflow conclusion is not success; inspect the run logs.")
        return 2
    print("Blender validation completed successfully.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
