"""Report helpers for the repair loop: pass/fail checks, signatures and round output."""

import hashlib
import json

import cli_util


def passed(report):
    """True only for a dict report with ok set, no error and non-empty passing checks."""
    if not isinstance(report, dict):
        return False
    if not report.get("ok") or report.get("error"):
        return False
    checks = report.get("checks")
    if not isinstance(checks, dict) or not checks:
        return False
    return all(bool(value) for value in checks.values())


def signature(report):
    if not isinstance(report, dict):
        report = {}
    error = report.get("error")
    if isinstance(error, str):
        error_tail = error.strip().splitlines()[-1:] or ""
    elif error:
        error_tail = [str(error)]
    else:
        error_tail = ""
    layout = report.get("layout") if isinstance(report.get("layout"), dict) else {}
    support = layout.get("support") if isinstance(layout.get("support"), dict) else {}
    raw_floating = layout.get("floating_parts") if isinstance(layout.get("floating_parts"), list) else []
    payload = {
        "error": error_tail,
        "checks": report.get("checks", {}),
        "warnings": report.get("warnings", []),
        "dims": report.get("dimensions", []),
        "layout": {key: layout.get(key) for key in ("z_min", "z_max", "on_ground")},
        "support_inverted": support.get("inverted_support"),
        "floating_parts": sorted(
            str(item.get("name", "")) for item in raw_floating if isinstance(item, dict)
        ),
    }
    raw = json.dumps(cli_util._json_safe(payload), sort_keys=True, allow_nan=False, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _safe_number(value, default=0.0):
    return cli_util.finite_number(value, default)


def print_round(index, total, report, fix_desc=None, fix_reason=None, verdict=None, judge_ok=None, stream=None):
    def emit(message):
        print(message, file=stream, flush=True)

    if not isinstance(report, dict):
        report = {}
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    if report.get("error"):
        state = "ERROR"
    elif passed(report):
        state = "PASS"
    else:
        failed = [k for k, v in checks.items() if not v]
        state = "FAIL (" + ", ".join(failed) + ")"
    dims = report.get("dimensions")
    if not isinstance(dims, (list, tuple)) or len(dims) < 3:
        dims = [0.0, 0.0, 0.0]
    dims = [_safe_number(value) for value in dims[:3]]
    emit(f"Round {index}/{total}: {state}  "
         f"dims={dims[0]:.2f}x{dims[1]:.2f}x{dims[2]:.2f}m  "
         f"non-manifold={report.get('non_manifold_edges', 0)}  "
         f"shells={report.get('loose_parts', 0)}")
    warnings = report.get("warnings") if isinstance(report.get("warnings"), list) else []
    for warning in warnings:
        emit(f"  warning: {warning}")
    layout = report.get("layout") if isinstance(report.get("layout"), dict) else {}
    if layout:
        support = layout.get("support") if isinstance(layout.get("support"), dict) else {}
        upright = "" if not support.get("inverted_support") else ", upright: NO (inverted_support)"
        floating = layout.get("floating_parts") if isinstance(layout.get("floating_parts"), list) else []
        floating_note = "" if not floating else ", floating parts: NO (" + ", ".join(
            str(item.get("name", "?")) if isinstance(item, dict) else "?" for item in floating[:4]
        ) + ")"
        overlaps = layout.get("overlaps") if isinstance(layout.get("overlaps"), list) else []
        emit(f"  layout: z_min={_safe_number(layout.get('z_min', 0)):.3f} m, "
             f"z_max={_safe_number(layout.get('z_max', 0)):.3f} m, "
             f"on ground: {'yes' if layout.get('on_ground') else 'NO'}{upright}{floating_note}, "
             f"overlapping part pairs: {len(overlaps)}")
    if report.get("error"):
        for line in str(report["error"]).strip().splitlines()[-4:]:
            emit(f"  error: {line}")
    if verdict:
        if verdict.get("error"):
            emit(f"  judge: unavailable ({verdict['error']})")
        else:
            emit(f"  judge: {'PASS' if judge_ok else 'FAIL'}  score={verdict.get('score')}/10")
            for problem in verdict.get("problems") or []:
                emit(f"    problem: {problem}")
            if verdict.get("fix"):
                emit(f"    judge fix: {verdict['fix']}")
    if fix_desc:
        emit(f"  fix: {fix_desc}")
    if fix_reason:
        emit(f"  stop: {fix_reason}")
