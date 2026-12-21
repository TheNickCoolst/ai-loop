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
import os
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cli_util  # noqa: E402
import geometry_diag  # noqa: E402
_as_text = cli_util._as_text
_json_safe = cli_util._json_safe
_print_json = cli_util.print_json
_number = cli_util.finite_number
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


def _terminate_process(proc, grace=1.0):
    """Stop a Blender process and its process group, then force kill if needed."""
    if proc.poll() is not None:
        return proc.returncode
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass
    else:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
        else:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
    return proc.returncode


def _run_blender_process(cmd, timeout):
    """Run Blender in its own process group and kill the whole group on timeout."""
    kwargs = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "errors": "replace",
    }
    if os.name == "posix":
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(cmd, **kwargs)
    except UnicodeError as exc:
        return None, "", f"could not decode Blender output: {exc}", False
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return None, "", f"could not start Blender: {exc}", False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        output = _as_text(stdout) + "\n" + _as_text(stderr)
        return proc.returncode, output, None, False
    except subprocess.TimeoutExpired as exc:
        partial_out = _as_text(exc.output)
        partial_err = _as_text(exc.stderr)
        returncode = _terminate_process(proc)
        try:
            stdout, stderr = proc.communicate(timeout=5)
            partial_out = _as_text(stdout) if stdout else partial_out
            partial_err = _as_text(stderr) if stderr else partial_err
        except (subprocess.TimeoutExpired, OSError, ValueError):
            pass
        output = partial_out + "\n" + partial_err
        error = f"Blender timed out after {timeout}s, killed (exit code {returncode})"
        return returncode, output, error, True
    except UnicodeError as exc:
        _terminate_process(proc)
        return None, "", f"could not decode Blender output: {exc}", False
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        _terminate_process(proc)
        return None, "", f"could not start Blender: {exc}", False


def _cleanup_incomplete_renders(out_dir):
    """Remove PNG files that are empty, not a PNG, or truncated."""
    renders_dir = os.path.join(out_dir, "renders")
    if not os.path.isdir(renders_dir):
        return []
    try:
        names = sorted(os.listdir(renders_dir))
    except OSError:
        return []
    removed = []
    for name in names:
        if not name.lower().endswith(".png"):
            continue
        path = os.path.join(renders_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "rb") as handle:
                raw = handle.read()
        except OSError:
            continue
        if cli_util.png_problem(raw) is not None:
            try:
                os.remove(path)
                removed.append(path)
            except OSError:
                pass
    return removed


def parse_report(output):
    """Return the report dict between the markers, or None when it is missing or broken."""
    if isinstance(output, (bytes, bytearray)):
        try:
            output = bytes(output).decode("utf-8")
        except UnicodeDecodeError:
            return None
    if not isinstance(output, str) or not output or MARK_BEGIN not in output or MARK_END not in output:
        return None
    chunk = output.split(MARK_BEGIN, 1)[1].split(MARK_END, 1)[0].strip()
    try:
        return cli_util.decode_json(chunk, require_object=True)
    except ValueError:
        return None


def validate_args(args):
    """Reject out-of-range CLI values with a clear message."""
    cli_util.require_positive(args, ("res", "samples", "timeout"))


def write_report(out_dir, report):
    """Write report.json. Returns an error message, or None on success."""
    path = os.path.join(out_dir, "report.json")
    try:
        cli_util.write_utf8_json(path, report, indent=2)
    except (OSError, TypeError, ValueError, UnicodeError) as exc:
        return f"could not write report.json: {exc}"
    return None


def run_json_summary(report, out_dir, script, returncode, wall_time):
    """Build the clean JSON summary printed by --json."""
    if not isinstance(report, dict):
        report = {}
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    failed = [name for name, value in checks.items() if not value]
    ok = (
        bool(report.get("ok"))
        and not report.get("error")
        and not failed
        and returncode in (0, None)
    )
    return _json_safe({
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
        "seconds": _number(wall_time),
    })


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


def _preflight_error(script, out_dir, error, returncode=None):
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
        "blender_returncode": returncode,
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


class _RunArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main():
    raw_argv = list(sys.argv[1:])
    json_mode = "--json" in raw_argv
    diagnose_mode = "--diagnose-only" in raw_argv
    parser = _RunArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    try:
        args = parser.parse_args()
    except ValueError as exc:
        if json_mode or diagnose_mode:
            script = os.path.abspath(raw_argv[0]) if raw_argv and not raw_argv[0].startswith("-") else ""
            if diagnose_mode:
                _print_json(_preflight_error(script, "", str(exc)))
            else:
                _print_json(_error_summary(script, "", str(exc), None))
            return 1
        parser.print_usage(sys.stderr)
        parser.exit(2, f"{parser.prog}: error: {exc}\n")

    script = os.path.abspath(args.script)
    stem = os.path.splitext(os.path.basename(script))[0]
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(HERE, "out", stem)

    def fail(message, returncode=None):
        if args.diagnose_only:
            _print_json(_preflight_error(script, out_dir, message, returncode))
        elif args.json:
            _print_json(_error_summary(script, out_dir, message, returncode))
        else:
            print(f"FAIL: {message}")
        return 1

    def stop(message):
        if args.diagnose_only or args.json:
            return fail(message)
        raise SystemExit(message)

    try:
        validate_args(args)
    except SystemExit as exc:
        message = str(exc) or "invalid command line arguments"
        if args.diagnose_only or args.json:
            return fail(message)
        raise

    if not os.path.isfile(script):
        return stop(f"build script not found: {script}")
    try:
        blender = find_blender(args.blender)
    except SystemExit as exc:
        return stop(str(exc) or "Blender not found")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        return stop(f"cannot create output folder {out_dir}: {exc}")

    report_path = os.path.join(out_dir, "report.json")
    try:
        if os.path.exists(report_path):
            os.remove(report_path)
    except OSError as exc:
        return stop(f"cannot replace report file {report_path}: {exc}")

    harness = os.path.join(HERE, "blender_harness.py")
    cmd = [
        blender, "--background", "--factory-startup", "--python-exit-code", "1",
        "--python", harness, "--", script, out_dir, str(args.res), str(args.samples),
    ]
    start = time.time()
    returncode, output, start_error, timed_out = _run_blender_process(cmd, args.timeout)
    if timed_out:
        removed = _cleanup_incomplete_renders(out_dir)
        if removed:
            start_error += f"; removed {len(removed)} incomplete render file(s)"
        try:
            if os.path.exists(report_path):
                os.remove(report_path)
        except OSError:
            pass
        report = None
    else:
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
        return fail(message, returncode)

    write_error = write_report(out_dir, report)
    if write_error:
        return fail(write_error, returncode)

    if args.diagnose_only:
        summary = geometry_diag.preflight_report(report)
        summary["script"] = script
        summary["out_dir"] = out_dir
        if returncode not in (0, None):
            summary["ok"] = False
            summary["failed"] = list(summary.get("failed") or []) + ["blender_exit"]
            summary["blender_returncode"] = returncode
        _print_json(summary)
        return 0 if summary["ok"] else 1

    wall_time = round(time.time() - start, 2)
    summary = run_json_summary(report, out_dir, script, returncode, wall_time)
    if args.json:
        _print_json(summary)
        return 0 if summary["ok"] else 1

    print_summary(report, out_dir, script, returncode)
    print(f"Wall time: {time.time() - start:.1f} s")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
