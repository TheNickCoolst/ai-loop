#!/usr/bin/env python3
"""Run a Blender build script headless, check the model, render views.

  python3 ai-loop/run.py ai-loop/example_mug.py
  python3 ai-loop/run.py path/to/model.py --out path/to/output --res 512 --samples 16
  python3 ai-loop/run.py path/to/model.py --diagnose-only   # compact pre-flight JSON only

--diagnose-only prints one compact JSON with the pre-flight checks (build,
on_ground, upright, connected, overlaps). No LLM or vision call is made.

Exit code 0: build script ran and the model passed the checks.
Exit code 1: build script failed, or a check failed, or no report came back.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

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
    if MARK_BEGIN not in output or MARK_END not in output:
        return None
    chunk = output.split(MARK_BEGIN, 1)[1].split(MARK_END, 1)[0].strip()
    try:
        return json.loads(chunk)
    except json.JSONDecodeError:
        return None


def validate_args(args):
    """Reject out-of-range CLI values with a clear message."""
    for name in ("res", "samples", "timeout"):
        value = getattr(args, name)
        if value <= 0:
            raise SystemExit(f"--{name} must be greater than 0, got {value}.")


def print_summary(report, out_dir, script):
    print(f"Build: {script}")
    if report.get("error"):
        print("  ERROR: the build script failed:")
        for line in report["error"].strip().splitlines()[-12:]:
            print("    " + line)
        print("  FAIL")
        return
    dims = report.get("dimensions", [0, 0, 0])
    checks = report.get("checks", {})
    print(f"  objects:    {len(report.get('objects', []))} ({', '.join(report.get('objects', [])[:6])})")
    print(f"  mesh:       {report.get('vertices', 0)} verts, {report.get('faces', 0)} faces, {report.get('triangles', 0)} tris")
    print(f"  dimensions: {dims[0]:.3f} x {dims[1]:.3f} x {dims[2]:.3f} m")
    print(f"  materials:  {report.get('materials', 0)}")
    print(f"  shells:     {report.get('loose_parts', 0)}")
    print(f"  manifold:   {'yes' if checks.get('watertight') else 'NO'} "
          f"(non-manifold edges: {report.get('non_manifold_edges', 0)}, boundary: {report.get('boundary_edges', 0)})")
    layout = report.get("layout") or {}
    if layout:
        ground = "yes" if layout.get("on_ground") else "NO"
        overlaps = len(layout.get("overlaps") or [])
        support = layout.get("support") or {}
        upside_down = " (UPSIDE DOWN)" if support.get("inverted_support") else ""
        floating = len(layout.get("floating_parts") or [])
        print(f"  layout:     z_min={layout.get('z_min', 0):.3f} m, z_max={layout.get('z_max', 0):.3f} m, "
              f"on ground: {ground}{upside_down}, overlapping part pairs: {overlaps}, "
              f"floating parts: {floating}")
    for warning in report.get("warnings", []):
        print(f"  warning:    {warning}")
    renders = report.get("renders", [])
    print(f"  renders:    {len(renders)} -> {os.path.join(out_dir, 'renders')}")
    print(f"  scene:      {report.get('blend', '')}")
    print(f"  time:       {report.get('seconds', 0)} s")
    failed = [name for name, value in checks.items() if not value]
    if failed:
        print(f"  failed checks: {', '.join(failed)}")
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
    args = parser.parse_args()
    validate_args(args)

    script = os.path.abspath(args.script)
    if not os.path.exists(script):
        raise SystemExit(f"build script not found: {script}")
    blender = find_blender(args.blender)
    stem = os.path.splitext(os.path.basename(script))[0]
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(HERE, "out", stem)
    os.makedirs(out_dir, exist_ok=True)

    harness = os.path.join(HERE, "blender_harness.py")
    cmd = [
        blender, "--background", "--factory-startup",
        "--python", harness, "--", script, out_dir, str(args.res), str(args.samples),
    ]
    start = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=args.timeout)
        output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        output += "\n" + ((exc.stderr or "") if isinstance(exc.stderr, str) else "")

    report = parse_report(output)
    if report is None:
        print(output[-3000:], file=sys.stderr)
        print("FAIL: no report from Blender (crash, timeout or wrong Blender binary).")
        return 1

    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    if args.diagnose_only:
        summary = geometry_diag.preflight_report(report)
        summary["script"] = script
        summary["out_dir"] = out_dir
        print(json.dumps(summary, indent=2))
        return 0 if summary["ok"] else 1
    print_summary(report, out_dir, script)
    print(f"Wall time: {time.time() - start:.1f} s")
    if not report.get("ok") or report.get("error"):
        return 1
    if any(not value for value in report.get("checks", {}).values()):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
