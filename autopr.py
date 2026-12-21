#!/usr/bin/env python3
"""Automatic pull request pipeline: branch, commit, test, PR, wait for CI, merge on green.

  # commit the uncommitted changes in a repo clone, open a PR, wait for the CI tests, merge when green
  python3 autopr.py --repo /path/to/clone --title "Add rule fixer test"

  # apply a patch file instead of the working tree changes
  python3 autopr.py --repo /path/to/clone --patch change.patch --title "Fix typo"

Options:
  --base main              base branch (default: main)
  --branch NAME            head branch (default: auto/<slug>-<timestamp>)
  --body TEXT              PR body
  --test "CMD"             local test command before the PR (default: python3 -m unittest discover -s tests -v)
  --skip-local-test        do not run the test command locally
  --no-merge               open the PR, wait for CI, do not merge
  --close-on-fail          close the PR when CI fails (default: leave it open with a comment)
  --timeout 900            seconds to wait for CI checks (default 900)
  --poll 10                seconds between check polls (default 10)
  --no-checks-wait 120     seconds to wait before giving up when no checks appear (default 120)
  --allow-no-checks        merge even when the repo reports no checks (default: fail)
  --dry-run                print the plan, change nothing on the remote
  --json                   print a JSON summary at the end

What it does:
  1. Checks the repo, the remote and gh auth.
  2. Creates the new branch from origin/<base> and brings in the change (working tree or patch).
  3. Runs the test command locally. A red local test stops the pipeline before any push.
  4. Commits, pushes the branch and opens the PR with gh.
  5. Polls the CI checks of the PR until they finish.
  6. All green -> squash merge and delete the branch. Red or timeout -> comment on the PR.

Exit code 0: the PR is merged (or green with --no-merge, or --dry-run passed).
Exit code 1: the pipeline stopped before a green PR or the merge failed.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime

FAIL_BUCKETS = ("fail", "cancel")
OK_BUCKETS = ("pass", "skipping")


def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _print_json_summary(summary):
    print(json.dumps(_json_safe(summary), indent=2, allow_nan=False), flush=True)


def run(cmd, cwd, check=True):
    command = " ".join(str(part) for part in cmd)
    try:
        proc = subprocess.run(cmd, cwd=cwd, text=True, errors="replace", capture_output=True)
    except (OSError, ValueError, UnicodeError) as exc:
        raise RuntimeError(f"could not start command: {command}: {exc}") from exc
    if check and proc.returncode != 0:
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-1500:]
        raise RuntimeError(f"command failed ({proc.returncode}): {command}\n{tail}")
    return proc


def gh(args, cwd, check=True):
    return run(["gh", *args], cwd, check=check)


def slugify(text):
    text = str(text or "")
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:40].strip("-") or "change"


def pr_number_from_url(url):
    match = re.search(r"/pull/(\d+)", str(url or ""))
    return int(match.group(1)) if match else None


def poll_checks(pr, timeout, poll, no_checks_wait):
    """Wait for the CI checks of a PR. Returns (ok, checks, message)."""
    start = time.time()
    checks = []
    while True:
        proc = gh(["pr", "checks", str(pr), "--json", "name,state,bucket"], None, check=False)
        raw = (proc.stdout or "").strip()
        try:
            parsed = json.loads(raw) if raw else []
        except json.JSONDecodeError:
            parsed = []
        checks = [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []
        buckets = [c.get("bucket") or "pending" for c in checks]
        if checks and not any(b == "pending" for b in buckets):
            failed = [c for c in checks if c.get("bucket") in FAIL_BUCKETS]
            if failed:
                names = ", ".join(
                    f"{c.get('name', 'check')}={c.get('state', c.get('bucket'))}" for c in failed
                )
                return False, checks, f"CI checks failed: {names}"
            if not any(b in OK_BUCKETS for b in buckets):
                return False, checks, "no CI check passed"
            return True, checks, "all CI checks passed"
        elapsed = time.time() - start
        if elapsed > timeout:
            return False, checks, f"timeout after {timeout}s waiting for CI checks"
        if not checks and elapsed > no_checks_wait:
            return False, checks, (
                f"no CI checks appeared within {no_checks_wait}s "
                "(does the repo have a workflow that runs on pull_request?)"
            )
        time.sleep(poll)


def discard_branch(repo, branch, base):
    """Return to the base branch and delete a local branch that was never pushed."""
    try:
        run(["git", "checkout", f"origin/{base}"], repo, check=False)
        run(["git", "branch", "-D", branch], repo, check=False)
    except RuntimeError:
        pass


class _CliError(Exception):
    pass


class _AutoprParser(argparse.ArgumentParser):
    def error(self, message):
        raise _CliError(message)


def main():
    raw_argv = list(sys.argv[1:])
    json_mode = "--json" in raw_argv
    parser = _AutoprParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=".", help="path to a git clone with a GitHub remote (default: .)")
    parser.add_argument("--title", required=True, help="commit subject and PR title")
    parser.add_argument("--body", default="", help="PR body")
    parser.add_argument("--base", default="main", help="base branch (default: main)")
    parser.add_argument("--branch", default="", help="head branch (default: auto/<slug>-<timestamp>)")
    parser.add_argument("--patch", default="", help="patch file to apply instead of the working tree changes")
    parser.add_argument("--test", default="python3 -m unittest discover -s tests -v",
                        help="local test command run before the PR")
    parser.add_argument("--skip-local-test", action="store_true")
    parser.add_argument("--no-merge", action="store_true", help="do not merge, report the PR state")
    parser.add_argument("--close-on-fail", action="store_true", help="close the PR when CI fails")
    parser.add_argument("--timeout", type=int, default=900, help="seconds to wait for CI (default 900)")
    parser.add_argument("--poll", type=int, default=10, help="seconds between CI polls (default 10)")
    parser.add_argument("--no-checks-wait", type=int, default=120, help="seconds to wait for the first check (default 120)")
    parser.add_argument("--allow-no-checks", action="store_true", help="merge even when no checks are reported")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and change nothing")
    parser.add_argument("--json", action="store_true", help="print a JSON summary at the end")
    try:
        args = parser.parse_args()
        if args.timeout <= 0:
            raise _CliError("--timeout must be greater than 0")
        if args.poll < 0:
            raise _CliError("--poll must be 0 or greater")
        if args.no_checks_wait < 0:
            raise _CliError("--no-checks-wait must be 0 or greater")
        if not args.title.strip():
            raise _CliError("--title must not be empty")
        if not args.skip_local_test and not args.test.strip():
            raise _CliError("--test must not be empty")
        if not args.base.strip():
            raise _CliError("--base must not be empty")
        if args.branch and not args.branch.strip():
            raise _CliError("--branch must not be empty")
        if not args.repo.strip():
            raise _CliError("--repo must not be empty")
    except _CliError as exc:
        message = str(exc)
        repo_hint = os.path.abspath(".")
        if "args" in locals() and isinstance(args.repo, str) and args.repo.strip():
            repo_hint = os.path.abspath(args.repo)
        summary = {"repo": repo_hint, "step": "init", "ok": False, "pr_url": None,
                   "pr_number": None, "merged": False, "checks": [], "message": message}
        if json_mode:
            print("FAIL: " + message, file=sys.stderr, flush=True)
            _print_json_summary(summary)
            return 1
        parser.print_usage(sys.stderr)
        print(f"{parser.prog}: error: {message}", file=sys.stderr)
        raise SystemExit(2)

    repo = os.path.abspath(args.repo)
    summary = {"repo": repo, "step": "init", "ok": False, "pr_url": None, "pr_number": None,
               "merged": False, "checks": [], "message": ""}

    def progress(message):
        print(message, file=sys.stderr if args.json else sys.stdout, flush=True)

    def finish(code, step, message):
        summary["step"] = step
        summary["ok"] = code == 0
        summary["message"] = message
        line = ("OK: " if code == 0 else "FAIL: ") + message
        if args.json:
            print(line, file=sys.stderr, flush=True)
            _print_json_summary(summary)
        else:
            print(line, flush=True)
        return code

    # --- 1. checks -----------------------------------------------------
    try:
        run(["git", "rev-parse", "--is-inside-work-tree"], repo)
        remote = run(["git", "remote", "get-url", "origin"], repo).stdout.strip()
        if "github.com" not in remote:
            return finish(1, "checks", f"origin is not a GitHub remote: {remote}")
        run(["gh", "auth", "status"], repo)
        if not args.patch and not run(["git", "status", "--porcelain"], repo).stdout.strip():
            return finish(1, "checks", "no changes in the working tree and no --patch given")
        if args.patch and not os.path.exists(os.path.abspath(args.patch)):
            return finish(1, "checks", f"patch file not found: {args.patch}")
    except RuntimeError as exc:
        return finish(1, "checks", str(exc))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    branch = args.branch or f"auto/{slugify(args.title)}-{stamp}"
    summary["branch"] = branch
    summary["base"] = args.base
    summary["title"] = args.title

    # --- 2. branch and change -----------------------------------------
    branch_created = False
    try:
        run(["git", "fetch", "origin"], repo)
        if run(["git", "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"], repo, check=False).returncode == 0:
            return finish(1, "branch", f"branch already exists: {branch}")
        run(["git", "checkout", "-b", branch, f"origin/{args.base}"], repo)
        branch_created = True
        if args.patch:
            run(["git", "apply", os.path.abspath(args.patch)], repo)
    except RuntimeError as exc:
        if branch_created:
            discard_branch(repo, branch, args.base)
        return finish(1, "branch", str(exc))

    # --- 3. local tests -----------------------------------------------
    if not args.skip_local_test:
        try:
            proc = subprocess.run(args.test, shell=True, cwd=repo, text=True, errors="replace", capture_output=True)
            if proc.returncode != 0:
                tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-1500:]
                discard_branch(repo, branch, args.base)
                return finish(1, "local test", f"local tests failed, nothing was pushed:\n{tail}")
        except (OSError, ValueError, UnicodeError, subprocess.SubprocessError) as exc:
            discard_branch(repo, branch, args.base)
            return finish(1, "local test", f"could not run the test command: {exc}")
    progress(f"Local tests passed: {args.test}")

    if args.dry_run:
        discard_branch(repo, branch, args.base)
        return finish(0, "dry-run", "plan is valid; no commit, push or PR was made")

    # --- 4. commit, push, PR ------------------------------------------
    try:
        run(["git", "add", "-A"], repo)
        if not run(["git", "status", "--porcelain"], repo).stdout.strip():
            discard_branch(repo, branch, args.base)
            return finish(1, "commit", "the change is empty after local tests")
        message = args.title + ("\n\n" + args.body if args.body else "")
        run(["git", "commit", "-m", message], repo)
        run(["git", "push", "-u", "origin", branch], repo)
        body = args.body or args.title
        proc = gh(["pr", "create", "--base", args.base, "--head", branch, "--title", args.title, "--body", body], repo)
        pr_url = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        pr_number = pr_number_from_url(pr_url)
        if pr_number is None:
            raise RuntimeError(f"could not read the PR number from: {pr_url}")
        summary["pr_url"] = pr_url
        summary["pr_number"] = pr_number
        progress(f"PR opened: {pr_url}")
    except RuntimeError as exc:
        return finish(1, "pr", str(exc))

    # --- 5. wait for CI -----------------------------------------------
    try:
        ok, checks, message = poll_checks(pr_number, args.timeout, args.poll, args.no_checks_wait)
    except RuntimeError as exc:
        return finish(1, "ci", f"could not read CI checks: {exc}")
    summary["checks"] = checks
    if not ok and not checks and args.allow_no_checks and "no CI checks appeared" in message:
        ok = True
        message = "no checks reported, allowed by --allow-no-checks"
    if not ok:
        try:
            gh(["pr", "comment", str(pr_number), "--body", f"Automatic test run failed: {message}"], repo, check=False)
            if args.close_on_fail:
                gh(["pr", "close", str(pr_number)], repo, check=False)
        except RuntimeError:
            pass
        return finish(1, "ci", message)

    # --- 6. merge ------------------------------------------------------
    if args.no_merge:
        return finish(0, "ci", f"CI green, PR left open ({pr_url})")
    try:
        gh(["pr", "merge", str(pr_number), "--squash", "--delete-branch"], repo)
        summary["merged"] = True
    except RuntimeError as exc:
        return finish(1, "merge", str(exc))
    return finish(0, "merged", f"PR merged: {pr_url}")


if __name__ == "__main__":
    sys.exit(main())
