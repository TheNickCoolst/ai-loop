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
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cli_util

_as_text = cli_util._as_text
_json_safe = cli_util._json_safe
_print_json = cli_util.print_json

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "run.py")


def validate_args(args):
    """Reject out-of-range CLI values with a clear message."""
    cli_util.require_positive(args, ("res", "samples", "timeout", "jobs"))


def find_scripts(patterns):
    """Expand glob patterns to a sorted list of unique Python files."""
    scripts = []
    for pattern in patterns or []:
        if not isinstance(pattern, str) or not pattern.strip() or "\x00" in pattern:
            continue
        try:
            matches = glob.glob(pattern)
            if not matches:
                matches = glob.glob(os.path.join(HERE, pattern))
        except (OSError, ValueError, TypeError):
            continue
        for path in matches:
            try:
                path = os.path.abspath(path)
            except (OSError, TypeError, ValueError):
                continue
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
    except UnicodeError as exc:
        return _error_result(script, "error", f"could not decode run.py output: {exc}")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return _error_result(script, "error", f"could not start run.py: {exc}")
    if isinstance(proc.stdout, (bytes, bytearray)):
        try:
            raw_stdout = bytes(proc.stdout).decode("utf-8")
        except UnicodeDecodeError as exc:
            return _error_result(script, "no_json", f"invalid UTF-8 in pre-flight output: {exc}")
    else:
        raw_stdout = _as_text(proc.stdout)
    raw_stderr = _as_text(proc.stderr)
    try:
        summary = cli_util.decode_json(raw_stdout or "", require_object=True)
    except ValueError as exc:
        if "non-finite" in str(exc):
            return _error_result(script, "no_json", "pre-flight output contains non-finite numbers")
        if str(exc).startswith("must be a JSON object"):
            return _error_result(script, "no_json", "pre-flight output was not a JSON object")
        tail = (raw_stdout + "\n" + raw_stderr).strip()[-400:]
        return _error_result(script, "no_json", tail)
    summary["script"] = script
    return _json_safe(summary)


def _script_stem(script):
    return os.path.splitext(os.path.basename(script))[0]


def _run_script(script, out_root, kwargs):
    stem = _script_stem(script)
    try:
        return preflight_script(script, os.path.join(out_root, stem), **kwargs)
    except Exception as exc:  # one broken check must not stop the whole batch
        return _error_result(script, "error", f"pre-flight crashed: {type(exc).__name__}: {exc}")


def _failed_entry(item):
    if not isinstance(item, dict):
        return {"script": None, "failed": ["error"]}
    failed = item.get("failed")
    if not isinstance(failed, list):
        failed = [str(failed)] if failed else []
    entry = {"script": item.get("script"), "failed": failed}
    if item.get("error"):
        entry["error"] = item.get("error")
    return entry


def _workers(jobs):
    try:
        value = int(jobs or 1)
    except (TypeError, ValueError, OverflowError):
        return 1
    return max(1, value)


def batch(scripts, out_root, jobs=1, **kwargs):
    """Run preflight_script for every script and build one overall summary."""
    workers = _workers(jobs)
    if workers == 1 or len(scripts) <= 1:
        results = [_run_script(script, out_root, kwargs) for script in scripts]
    else:
        groups = {}
        for index, script in enumerate(scripts):
            groups.setdefault(_script_stem(script), []).append((index, script))

        def run_group(items):
            return [(index, _run_script(script, out_root, kwargs)) for index, script in items]

        results = [None] * len(scripts)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_group, items) for items in groups.values()]
            for future in futures:
                for index, result in future.result():
                    results[index] = result
    passed = sum(1 for item in results if item.get("ok"))
    failed_entries = [_failed_entry(item) for item in results if not item.get("ok")]
    if not results:
        error = "no scripts to check"
    elif failed_entries:
        if len(results) == 1:
            entry = failed_entries[0]
            error = entry.get("error") or (
                "preflight failed: " + ", ".join(str(part) for part in entry.get("failed") or ["unknown"])
            )
        else:
            error = f"{len(failed_entries)} of {len(results)} scripts failed"
    else:
        error = None
    return {
        "stage": "batch_preflight",
        "ok": bool(results) and passed == len(results),
        "count": len(results),
        "passed": passed,
        "jobs": workers,
        "failed": failed_entries,
        "scripts": results,
        "error": error,
    }


class _BatchArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _error_summary(message, jobs=1):
    return {
        "stage": "batch_preflight", "ok": False, "count": 0, "passed": 0, "jobs": jobs,
        "failed": [], "scripts": [], "error": message,
    }


def main(argv=None):
    raw_args = list(sys.argv[1:] if argv is None else argv)
    json_mode = "--json" in raw_args
    parser = _BatchArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    try:
        args = parser.parse_args(argv)
    except ValueError as exc:
        if json_mode:
            _print_json(_error_summary(str(exc)))
            return 1
        parser.print_usage(sys.stderr)
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    try:
        validate_args(args)
    except SystemExit as exc:
        if json_mode:
            _print_json(_error_summary(str(exc) or "invalid command line arguments", args.jobs))
            return 1
        raise

    patterns = args.patterns or [os.path.join(HERE, "example_*.py")]
    scripts = find_scripts(patterns)
    if not scripts:
        _print_json(_error_summary("no scripts found for patterns: " + ", ".join(patterns), args.jobs))
        return 1
    summary = batch(
        scripts, args.out, jobs=args.jobs, res=args.res, samples=args.samples,
        timeout=args.timeout, blender=args.blender or None,
    )
    if args.json:
        _print_json(summary)
    else:
        for item in summary["scripts"]:
            name = os.path.basename(item.get("script", "?"))
            if item.get("ok"):
                print(f"{name}: OK")
            else:
                failed = ", ".join(str(part) for part in (item.get("failed") or [])) or "unknown"
                print(f"{name}: FAIL ({failed})")
                for warning in (item.get("warnings") or [])[:3]:
                    print(f"  warning: {warning}")
        print(f"Batch pre-flight: {summary['passed']}/{summary['count']} OK")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
