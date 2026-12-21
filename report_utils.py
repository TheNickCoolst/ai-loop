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


def print_round(index, total, report, fix_desc=None, fix_reason=None, verdict=None, judge_ok=None):
    if report.get("error"):
        state = "ERROR"
    elif passed(report):
        state = "PASS"
    else:
        failed = [k for k, v in report.get("checks", {}).items() if not v]
        state = "FAIL (" + ", ".join(failed) + ")"
    dims = report.get("dimensions", [0, 0, 0])
    print(f"Round {index}/{total}: {state}  "
          f"dims={dims[0]:.2f}x{dims[1]:.2f}x{dims[2]:.2f}m  "
          f"non-manifold={report.get('non_manifold_edges', 0)}  "
          f"shells={report.get('loose_parts', 0)}", flush=True)
    for warning in report.get("warnings", []):
        print(f"  warning: {warning}", flush=True)
    layout = report.get("layout") or {}
    if layout:
        support = layout.get("support") or {}
        upright = "" if not support.get("inverted_support") else ", upright: NO (inverted_support)"
        floating = layout.get("floating_parts") or []
        floating_note = "" if not floating else ", floating parts: NO (" + ", ".join(
            str(item.get("name", "?")) for item in floating[:4]
        ) + ")"
        print(f"  layout: z_min={layout.get('z_min', 0):.3f} m, z_max={layout.get('z_max', 0):.3f} m, "
              f"on ground: {'yes' if layout.get('on_ground') else 'NO'}{upright}{floating_note}, "
              f"overlapping part pairs: {len(layout.get('overlaps') or [])}", flush=True)
    if report.get("error"):
        for line in report["error"].strip().splitlines()[-4:]:
            print(f"  error: {line}", flush=True)
    if verdict:
        if verdict.get("error"):
            print(f"  judge: unavailable ({verdict['error']})", flush=True)
        else:
            print(f"  judge: {'PASS' if judge_ok else 'FAIL'}  score={verdict.get('score')}/10", flush=True)
            for problem in verdict.get("problems") or []:
                print(f"    problem: {problem}", flush=True)
            if verdict.get("fix"):
                print(f"    judge fix: {verdict['fix']}", flush=True)
    if fix_desc:
        print(f"  fix: {fix_desc}", flush=True)
    if fix_reason:
        print(f"  stop: {fix_reason}", flush=True)
