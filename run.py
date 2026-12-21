#!/usr/bin/env python3
"""Run a Blender build script headless, check the model, render views.

  python3 ai-loop/run.py ai-loop/example_mug.py
  python3 ai-loop/run.py path/to/model.py --out path/to/output --res 512 --samples 16
  python3 ai-loop/run.py path/to/model.py --diagnose-only   # compact pre-flight JSON only
  python3 ai-loop/run.py path/to/model.py --json            # one clean JSON summary

--diagnose-only prints one compact JSON with the pre-flight checks (build,
on_ground, upright, connected, overlaps). No LLM or vision call is made.
--json prints one clean JSON summary of the run on stdout.

Exit code 0: build script ran, the report is valid and all checks passed.
Exit code 1: build script failed, a check failed, no valid report came back,
Blender exited with a non-zero code, or the report could not be written.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cli_util  # noqa: E402
import geometry_diag  # noqa: E402
MARK_BEGIN = "===BLENDER_AI_REPORT_BEGIN==="
MARK_END = "===BLENDER_AI_REPORT_END==="


def find_blender(explicit):
    candidates = [
        explicit,
        os.environ.get("BLENDER_BIN"),
        os.path.join(ROOT, "Blender.app", "Contents", "MacOS", "Blender"),
        "/Applications/Blender.app/Contents/MacOS/Blender",
        shutil.which("blender"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    raise SystemExit("Blender not found. Pass --blender /path/to/blender or set BLENDER_BIN.")


def parse_report(output):
    """Return the report dict between the markers, or None when it is missing or broken."""
    if not output or MARK_BEGIN not in output or MARK_END not in output:
        return None
    chunk = output.split(MARK_BEGIN, 1)[1].split(MARK_END, 1)[0].strip()
    try:
        data = json.loads(chunk)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def validate_args(args):
    """Reject out-of-range CLI values with a clear message."""
    cli_util.require_positive(args, ("res", "samples", "timeout"))


def _number(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def write_report(out_dir, report):
    """Write report.json. Returns an error message, or None on success."""
    path = os.path.join(out_dir, "report.json")
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    except (OSError, TypeError, ValueError) as exc:
        return f"could not write report.json: {exc}"
    return None


def run_json_summary(report, out_dir, script, returncode, wall_time):
    """Build the clean JSON summary printed by --json."""
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    failed = [name for name, value in checks.items() if not value]
    ok = (
        bool(report.get("ok"))
        and not report.get("error")
        and not failed
        and returncode in (0, None)
    )
    return {
        "stage": "run",
        "script": script,
        "out_dir": out_dir,
        "ok": ok,
        "failed": failed,
        "checks": checks,
        "error": report.get("error"),
        "error_stage": report.get("error_stage"),
        "error_type": report.get("error_type"),
        "warnings": report.get("warnings") if isinstance(report.get("warnings"), list) else [],
        "layout": report.get("layout") if isinstance(report.get("layout"), dict) else {},
        "renders": report.get("renders") if isinstance(report.get("renders"), list) else [],
        "blender_returncode": returncode,
        "seconds": wall_time,
    }


def _error_summary(script, out_dir, error, returncode):
    return {
        "stage": "run",
        "script": script,
        "out_dir": out_dir,
        "ok": False,
        "failed": ["build"],
        "checks": {},
        "error": error,
        "error_stage": None,
        "error_type": None,
        "warnings": [],
        "layout": {},
        "renders": [],
        "blender_returncode": returncode,
        "seconds": None,
    }


def _preflight_error(script, out_dir, error):
    return {
        "stage": "preflight",
        "script": script,
        "out_dir": out_dir,
        "ok": False,
        "checks": {},
        "failed": ["build"],
        "layout": {},
        "warnings": [],
        "error": error,
        "dimensions": [],
    }


def print_summary(report, out_dir, script, blender_returncode=None):
    print(f"Build: {script}")
    if report.get("error"):
        print("  ERROR: the build script failed:")
        for line in str(report["error"]).strip().splitlines()[-12:]:
            print("    " + line)
        print("  FAIL")
        return
    objects = report.get("objects") if isinstance(report.get("objects"), list) else []
    dims = report.get("dimensions")
    if not isinstance(dims, (list, tuple)) or len(dims) < 3:
        dims = [0.0, 0.0, 0.0]
    dims = [_number(value) for value in dims[:3]]
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    layout = report.get("layout") if isinstance(report.get("layout"), dict) else {}
    warnings = report.get("warnings") if isinstance(report.get("warnings"), list) else []
    renders = report.get("renders") if isinstance(report.get("renders"), list) else []
    print(f"  objects:    {len(objects)} ({', '.join(str(name) for name in objects[:6])})")
    print(f"  mesh:       {report.get('vertices', 0)} verts, {report.get('faces', 0)} faces, {report.get('triangles', 0)} tris")
    print(f"  dimensions: {dims[0]:.3f} x {dims[1]:.3f} x {dims[2]:.3f} m")
    print(f"  materials:  {report.get('materials', 0)}")
    print(f"  shells:     {report.get('loose_parts', 0)}")
    print(f"  manifold:   {'yes' if checks.get('watertight') else 'NO'} "
          f"(non-manifold edges: {report.get('non_manifold_edges', 0)}, boundary: {report.get('boundary_edges', 0)})")
    if layout:
        ground = "yes" if layout.get("on_ground") else "NO"
        overlaps_list = layout.get("overlaps") if isinstance(layout.get("overlaps"), list) else []
        support = layout.get("support") if isinstance(layout.get("support"), dict) else {}
        upside_down = " (UPSIDE DOWN)" if support.get("inverted_support") else ""
        floating_list = layout.get("floating_parts") if isinstance(layout.get("floating_parts"), list) else []
        print(f"  layout:     z_min={_number(layout.get('z_min')):.3f} m, "
              f"z_max={_number(layout.get('z_max')):.3f} m, "
              f"on ground: {ground}{upside_down}, overlapping part pairs: {len(overlaps_list)}, "
              f"floating parts: {len(floating_list)}")
    for warning in warnings:
        print(f"  warning:    {warning}")
    print(f"  renders:    {len(renders)} -> {os.path.join(out_dir, 'renders')}")
    print(f"  scene:      {report.get('blend', '')}")
    print(f"  time:       {_number(report.get('seconds'))} s")
    failed = [name for name, value in checks.items() if not value]
    if failed:
        print(f"  failed checks: {', '.join(str(name) for name in failed)}")
    if blender_returncode not in (None, 0):
        print(f"  blender:    exit code {blender_returncode}")
    if failed or blender_returncode not in (None, 0):
        print("  FAIL")
    else:
        print("  OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script", help="Blender bpy build script to run")
    parser.add_argument("--out", help="output folder (default: ai-loop/out/<script name>)")
    parser.add_argument("--blender", help="path to the Blender binary")
    parser.add_argument("--res", type=int, default=512, help="render width/height in pixels (default 512)")
    parser.add_argument("--samples", type=int, default=16, help="render samples (default 16)")
    parser.add_argument("--timeout", type=int, default=300, help="seconds before Blender is stopped (default 300)")
    parser.add_argument("--diagnose-only", action="store_true",
                        help="print only a compact pre-flight JSON (build, on_ground, upright, connected, overlaps)")
    parser.add_argument("--json", action="store_true",
                        help="print one clean JSON summary instead of the human-readable report")
    args = parser.parse_args()
    validate_args(args)

    script = os.path.abspath(args.script)
    if not os.path.exists(script):
        raise SystemExit(f"build script not found: {script}")
    blender = find_blender(args.blender)
    stem = os.path.splitext(os.path.basename(script))[0]
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(HERE, "out", stem)
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        raise SystemExit(f"cannot create output folder {out_dir}: {exc}") from exc

    report_path = os.path.join(out_dir, "report.json")
    try:
        if os.path.exists(report_path):
            os.remove(report_path)
    except OSError as exc:
        raise SystemExit(f"cannot replace report file {report_path}: {exc}") from exc

    harness = os.path.join(HERE, "blender_harness.py")
    cmd = [
        blender, "--background", "--factory-startup", "--python-exit-code", "1",
        "--python", harness, "--", script, out_dir, str(args.res), str(args.samples),
    ]
    start = time.time()
    returncode = None
    output = ""
    start_error = None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=args.timeout)
        returncode = proc.returncode
        output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except subprocess.TimeoutExpired as exc:
        partial_stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        partial_stderr = exc.stderr if isinstance(exc.stderr, str) else ""
        output = partial_stdout + "\n" + partial_stderr
        start_error = f"Blender timed out after {args.timeout}s"
    except OSError as exc:
        start_error = f"could not start Blender: {exc}"

    report = parse_report(output)
    if report is None:
        detail = start_error or (
            f"Blender exit code {returncode}" if returncode not in (None, 0) else "broken or missing report"
        )
        message = (
            f"no report from Blender ({detail}; crash, timeout, "
            "invalid report or wrong Blender binary)"
        )
        if output.strip():
            print(output[-3000:], file=sys.stderr)
        if args.diagnose_only:
            print(json.dumps(_preflight_error(script, out_dir, message), indent=2))
            return 1
        if args.json:
            print(json.dumps(_error_summary(script, out_dir, message, returncode), indent=2))
            return 1
        print(f"FAIL: {message}")
        return 1

    write_error = write_report(out_dir, report)
    if write_error:
        if args.diagnose_only:
            print(json.dumps(_preflight_error(script, out_dir, write_error), indent=2))
            return 1
        if args.json:
            print(json.dumps(_error_summary(script, out_dir, write_error, returncode), indent=2))
            return 1
        print(f"FAIL: {write_error}")
        return 1

    if args.diagnose_only:
        summary = geometry_diag.preflight_report(report)
        summary["script"] = script
        summary["out_dir"] = out_dir
        if returncode not in (0, None):
            summary["ok"] = False
            summary["failed"] = list(summary.get("failed") or []) + ["blender_exit"]
            summary["blender_returncode"] = returncode
        print(json.dumps(summary, indent=2))
        return 0 if summary["ok"] else 1

    wall_time = round(time.time() - start, 2)
    summary = run_json_summary(report, out_dir, script, returncode, wall_time)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0 if summary["ok"] else 1

    print_summary(report, out_dir, script, returncode)
    print(f"Wall time: {time.time() - start:.1f} s")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
