"""Report helpers for the repair loop: pass/fail checks, signatures and round output."""

import hashlib
import json


def passed(report):
    return bool(report.get("ok")) and not report.get("error") and all(
        bool(value) for value in report.get("checks", {}).values()
    )


def signature(report):
    raw = json.dumps({
        "error": (report.get("error") or "").strip().splitlines()[-1:] or "",
        "checks": report.get("checks", {}),
        "warnings": report.get("warnings", []),
        "dims": report.get("dimensions", []),
        "layout": {
            key: (report.get("layout") or {}).get(key) for key in ("z_min", "z_max", "on_ground")
        },
        "support_inverted": ((report.get("layout") or {}).get("support") or {}).get("inverted_support"),
        "floating_parts": sorted(
            item.get("name", "")
            for item in ((report.get("layout") or {}).get("floating_parts") or [])
            if isinstance(item, dict)
        ),
    }, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _safe_number(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number and abs(number) != float("inf") else default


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
