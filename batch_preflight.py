#!/usr/bin/env python3
"""Pre-flight check over several build scripts, without any LLM or vision call.

  python3 ai-loop/batch_preflight.py
  python3 ai-loop/batch_preflight.py "ai-loop/example_*.py" --out ai-loop/out/preflight
  python3 ai-loop/batch_preflight.py "ai-loop/example_*.py" --jobs 4 --json

Each script runs through run.py --diagnose-only (one Blender run, 128 px
renders). --jobs N checks up to N scripts at the same time (default 1) and
keeps the script order in the summary. The checks are build, on_ground, upright,
connected and overlaps. The JSON summary has stage, ok, count, passed, jobs,
failed (script, failed checks, error) and one result object per script.
Exit code 0: every script passed. Exit code 1: at least one script failed,
no script matched, or a script could not be checked.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cli_util

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "run.py")


def validate_args(args):
    """Reject out-of-range CLI values with a clear message."""
    cli_util.require_positive(args, ("res", "samples", "timeout", "jobs"))


def find_scripts(patterns):
    """Expand glob patterns to a sorted list of unique Python files."""
    scripts = []
    for pattern in patterns or []:
        matches = glob.glob(pattern)
        if not matches:
            matches = glob.glob(os.path.join(HERE, pattern))
        for path in matches:
            path = os.path.abspath(path)
            if os.path.isfile(path) and path not in scripts:
                scripts.append(path)
    return scripts


def _error_result(script, failed, error):
    return {
        "script": script, "ok": False, "failed": [failed], "checks": {},
        "error": error, "warnings": [], "layout": {},
    }


def preflight_script(script, out_dir, res=128, samples=4, timeout=300, blender=None, python=None):
    """Run one script through run.py --diagnose-only and return its summary dict."""
    cmd = [
        python or sys.executable, RUN, script, "--out", out_dir, "--diagnose-only",
        "--res", str(res), "--samples", str(samples), "--timeout", str(timeout),
    ]
    if blender:
        cmd += ["--blender", blender]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout + 30)
    except subprocess.TimeoutExpired:
        return _error_result(script, "timeout", "timeout")
    except OSError as exc:
        return _error_result(script, "error", f"could not start run.py: {exc}")
    try:
        summary = json.loads(proc.stdout or "")
    except json.JSONDecodeError:
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-400:]
        return _error_result(script, "no_json", tail)
    if not isinstance(summary, dict):
        return _error_result(script, "no_json", "pre-flight output was not a JSON object")
    summary["script"] = script
    return summary


def _run_script(script, out_root, kwargs):
    stem = os.path.splitext(os.path.basename(script))[0]
    try:
        return preflight_script(script, os.path.join(out_root, stem), **kwargs)
    except Exception as exc:  # one broken check must not stop the whole batch
        return _error_result(script, "error", f"pre-flight crashed: {type(exc).__name__}: {exc}")


def _failed_entry(item):
    entry = {"script": item.get("script"), "failed": item.get("failed") or []}
    if item.get("error"):
        entry["error"] = item.get("error")
    return entry


def batch(scripts, out_root, jobs=1, **kwargs):
    """Run preflight_script for every script and build one overall summary."""
    workers = max(1, int(jobs or 1))
    if workers == 1 or len(scripts) <= 1:
        results = [_run_script(script, out_root, kwargs) for script in scripts]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_script, script, out_root, kwargs) for script in scripts]
            results = [future.result() for future in futures]
    passed = sum(1 for item in results if item.get("ok"))
    return {
        "stage": "batch_preflight",
        "ok": bool(results) and passed == len(results),
        "count": len(results),
        "passed": passed,
        "jobs": workers,
        "failed": [_failed_entry(item) for item in results if not item.get("ok")],
        "scripts": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("patterns", nargs="*", default=None,
                        help="glob patterns of build scripts (default: example_*.py in ai-loop/)")
    parser.add_argument("--out", default=os.path.join(HERE, "out", "preflight"),
                        help="output root folder (default: ai-loop/out/preflight)")
    parser.add_argument("--res", type=int, default=128, help="render width/height in pixels (default 128)")
    parser.add_argument("--samples", type=int, default=4, help="render samples (default 4)")
    parser.add_argument("--timeout", type=int, default=300, help="Blender timeout per script in seconds (default 300)")
    parser.add_argument("--jobs", type=int, default=1, help="scripts to check at the same time (default 1)")
    parser.add_argument("--blender", default="", help="path to the Blender binary")
    parser.add_argument("--json", action="store_true", help="print the full JSON summary")
    args = parser.parse_args(argv)
    validate_args(args)

    patterns = args.patterns or [os.path.join(HERE, "example_*.py")]
    scripts = find_scripts(patterns)
    if not scripts:
        print(json.dumps({
            "stage": "batch_preflight", "ok": False, "count": 0, "passed": 0, "jobs": args.jobs,
            "failed": [], "scripts": [],
            "error": "no scripts found for patterns: " + ", ".join(patterns),
        }, indent=2))
        return 1
    summary = batch(
        scripts, args.out, jobs=args.jobs, res=args.res, samples=args.samples,
        timeout=args.timeout, blender=args.blender or None,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        for item in summary["scripts"]:
            name = os.path.basename(item.get("script", "?"))
            if item.get("ok"):
                print(f"{name}: OK")
            else:
                failed = ", ".join(item.get("failed") or []) or "unknown"
                print(f"{name}: FAIL ({failed})")
                for warning in (item.get("warnings") or [])[:3]:
                    print(f"  warning: {warning}")
        print(f"Batch pre-flight: {summary['passed']}/{summary['count']} OK")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
