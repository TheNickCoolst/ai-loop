#!/usr/bin/env python3
"""Automatic repair loop: run a build script, check it, fix it, run again.

  python3 ai-loop/loop.py ai-loop/example_open_plate.py
  python3 ai-loop/loop.py my_model.py --max-rounds 6 --fixer rules
  BLENDER_AI_LLM_URL=http://localhost:11434/v1 BLENDER_AI_LLM_MODEL=qwen2.5-coder \\
      python3 ai-loop/loop.py my_model.py --fixer llm

Each round runs the current build script in Blender (through run.py), reads the
report, and if a check fails, asks a fixer for a new version of the script.

Fixers:
  rules  offline, deterministic: closes open meshes (Solidify), removes loose
         vertices and degenerate faces, scales the model to the target size,
         and moves the model so its lowest point touches the ground (z = 0).
  llm    any OpenAI-compatible /chat/completions endpoint. It gets the current
         script, the report JSON, and the check rules, and returns a full new
         script. Needs BLENDER_AI_LLM_URL and BLENDER_AI_LLM_MODEL (optional
         BLENDER_AI_LLM_KEY).
  auto   uses llm when BLENDER_AI_LLM_URL and BLENDER_AI_LLM_MODEL are set,
         else rules.

  python3 ai-loop/loop.py my_model.py --diagnose-only

The loop stops when all checks pass, when a round makes no progress, when the
fixer has no fix, or when --max-rounds is reached.

--diagnose-only is a fast pre-flight check: one Blender run, no fixer, no LLM
and no vision judge. It prints one compact JSON with the checks build,
on_ground, upright, connected and overlaps, and exits 0 (pass) or 1 (fail).
Output: ai-loop/out/<script name>-loop/
  round_1/ ... round_N/   build.py, report.json, renders/, scene.blend
  final.py                the last script that passed all checks (or the last try)
  history.json            one entry per round
Exit code 0: a round passed all checks. Exit code 1: stopped without success.

Helper modules (re-exported here for existing callers):
  rules_fixer.py      deterministic rules fixer and its state block
  repair_prompts.py   system prompt and repair prompt formatting
  llm_client.py       chat completion client and code extractor
  report_utils.py     pass/signature helpers and round printing
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cli_util  # noqa: E402
import geometry_diag  # noqa: E402
import judge as judge_mod  # noqa: E402
from llm_client import chat_completion, extract_code  # noqa: E402
from repair_prompts import SYSTEM_PROMPT, build_user_prompt, format_layout_prompt  # noqa: E402
from report_utils import passed, print_round, signature  # noqa: E402
from rules_fixer import (  # noqa: E402
    RULE_BEGIN,
    RULE_END,
    RULE_STATE_PREFIX,
    build_rule_block,
    floating_obj_moves,
    merge_floating_moves,
    read_rule_state,
    rule_fix,
    strip_rule_block,
)

RUN = os.path.join(HERE, "run.py")


def validate_args(args):
    """Reject out-of-range CLI values with a clear message."""
    cli_util.require_positive(args, ("max_rounds", "timeout", "res", "samples", "target_size"))
    cli_util.require_range(args, "min_score", 1, 10)


def llm_fix(script_text, report, cfg, task="", history=None):
    """Return (new_script, description) or (None, reason)."""
    prompt = build_user_prompt(script_text, report, task=task, history=history)
    reason = "no reply"
    for attempt in range(3):
        try:
            content = chat_completion(cfg, SYSTEM_PROMPT, prompt)
        except RuntimeError as exc:
            reason = str(exc)
            time.sleep(1.5)
            continue
        code = extract_code(content, exclude=script_text)
        if code is not None and code != script_text:
            return code, f"LLM ({cfg['model']}) rewrote the script"
        reason = "the LLM reply had no new Python code" if code is None else "the LLM returned the unchanged script"
        prompt += (
            f"\n\nYour last reply was not usable ({reason}). "
            "You MUST return a different, complete script that solves the problems listed above. "
            "Answer with one ```python code block only."
        )
    return None, reason


def pick_fixer(args):
    env_url = os.environ.get("BLENDER_AI_LLM_URL", "")
    env_model = os.environ.get("BLENDER_AI_LLM_MODEL", "")
    if args.fixer == "rules":
        return "rules", None
    cfg = {
        "url": args.llm_url or env_url,
        "model": args.llm_model or env_model,
        "key": args.llm_key or os.environ.get("BLENDER_AI_LLM_KEY", ""),
    }
    if args.fixer == "llm":
        if not cfg["url"] or not cfg["model"]:
            raise SystemExit("--fixer llm needs --llm-url and --llm-model, or BLENDER_AI_LLM_URL and BLENDER_AI_LLM_MODEL.")
        return "llm", cfg
    if cfg["url"] and cfg["model"]:
        return "llm", cfg
    return "rules", None


def diagnose_only(args, start_script):
    """Pre-flight check: one Blender run, compact JSON, no fixer, no LLM, no judge."""
    stem = os.path.splitext(os.path.basename(start_script))[0]
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(HERE, "out", stem + "-preflight")
    round_dir = os.path.join(out_dir, "preflight")
    os.makedirs(round_dir, exist_ok=True)
    round_script = os.path.join(round_dir, "build.py")
    shutil.copyfile(start_script, round_script)
    report = run_round(round_script, round_dir, args)
    summary = geometry_diag.preflight_report(report)
    summary["script"] = start_script
    summary["out_dir"] = out_dir
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["ok"] else 1


def run_round(script_path, round_dir, args):
    cmd = [
        sys.executable, RUN, script_path,
        "--out", round_dir,
        "--res", str(args.res),
        "--samples", str(args.samples),
        "--timeout", str(args.timeout),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    report_path = os.path.join(round_dir, "report.json")
    report = None
    if os.path.exists(report_path):
        try:
            with open(report_path, encoding="utf-8") as handle:
                report = json.load(handle)
        except (OSError, ValueError):
            report = None
    if report is None:
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-1500:]
        return {"ok": False, "error": "Blender run failed without a report:\n" + tail,
                "checks": {}, "warnings": [], "objects": [], "renders": []}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script", help="Blender bpy build script to start from")
    parser.add_argument("--out", help="output folder (default: ai-loop/out/<script name>-loop)")
    parser.add_argument("--max-rounds", type=int, default=5, help="maximum Blender runs (default 5)")
    parser.add_argument("--fixer", choices=("auto", "rules", "llm"), default="auto")
    parser.add_argument("--target-size", type=float, default=1.0, help="target largest dimension in meters (default 1.0)")
    parser.add_argument("--task", default="", help="text description of the model; passed to the LLM fixer so repairs keep the goal")
    parser.add_argument("--res", type=int, default=512, help="render resolution passed to run.py")
    parser.add_argument("--samples", type=int, default=16, help="render samples passed to run.py")
    parser.add_argument("--timeout", type=int, default=300, help="Blender timeout per round in seconds")
    parser.add_argument("--llm-url", default="", help="OpenAI-compatible base URL")
    parser.add_argument("--llm-model", default="", help="model id")
    parser.add_argument("--llm-key", default="", help="API key (prefer BLENDER_AI_LLM_KEY env var)")
    parser.add_argument("--judge-url", default="", help="vision model base URL (default: --llm-url or BLENDER_AI_VISION_URL)")
    parser.add_argument("--judge-model", default="", help="vision model id; enables the vision judge when set")
    parser.add_argument("--judge-key", default="", help="vision model key (default: BLENDER_AI_VISION_KEY)")
    parser.add_argument("--min-score", type=int, default=7, help="vision judge score needed to pass (default 7)")
    parser.add_argument("--diagnose-only", action="store_true",
                        help="pre-flight check only: one Blender run, compact JSON, no fixer, no LLM, no vision judge")
    args = parser.parse_args()
    validate_args(args)

    start_script = os.path.abspath(args.script)
    if not os.path.exists(start_script):
        raise SystemExit(f"build script not found: {start_script}")
    if args.diagnose_only:
        return diagnose_only(args, start_script)
    fixer_name, llm_cfg = pick_fixer(args)

    judge_model = args.judge_model or os.environ.get("BLENDER_AI_VISION_MODEL", "")
    judge_url = args.judge_url or os.environ.get("BLENDER_AI_VISION_URL", "")
    if judge_model and not judge_url and llm_cfg:
        judge_url = llm_cfg["url"]
    if judge_model and not judge_url:
        raise SystemExit("--judge-model needs --judge-url or BLENDER_AI_VISION_URL (or --llm-url).")
    judge_key = args.judge_key or os.environ.get("BLENDER_AI_VISION_KEY", "") or (llm_cfg or {}).get("key", "")
    judge_enabled = bool(judge_model)
    if judge_enabled and not args.task:
        raise SystemExit("The vision judge needs a task description: pass --task \"...\".")

    stem = os.path.splitext(os.path.basename(start_script))[0]
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(HERE, "out", stem + "-loop")
    os.makedirs(out_dir, exist_ok=True)

    with open(start_script, encoding="utf-8") as handle:
        current_text = handle.read()
    fixed_path = os.path.join(out_dir, "current.py")
    with open(fixed_path, "w", encoding="utf-8") as handle:
        handle.write(current_text)

    history = []
    attempt_log = []
    last_sig = None
    ok = False
    stop_reason = "maximum rounds reached"

    for round_index in range(1, args.max_rounds + 1):
        round_dir = os.path.join(out_dir, f"round_{round_index}")
        os.makedirs(round_dir, exist_ok=True)
        round_script = os.path.join(round_dir, "build.py")
        with open(round_script, "w", encoding="utf-8") as handle:
            handle.write(current_text)

        report = run_round(round_script, round_dir, args)
        checks_ok = passed(report)
        entry = {
            "round": round_index,
            "passed": False,
            "checks": report.get("checks", {}),
            "warnings": report.get("warnings", []),
            "error": report.get("error"),
            "dimensions": report.get("dimensions", []),
            "renders": report.get("renders", []),
            "judge": None,
            "fix": None,
            "stop": None,
        }

        verdict = None
        judge_ok = True
        if checks_ok and judge_enabled:
            verdict = judge_mod.judge_renders(
                args.task, report.get("renders", []), judge_url, judge_model, judge_key,
                layout=report.get("layout"),
            )
            entry["judge"] = verdict
            if not verdict.get("error"):
                judge_ok = bool(verdict.get("matches")) and int(verdict.get("score") or 0) >= args.min_score
            with open(os.path.join(round_dir, "judge.json"), "w", encoding="utf-8") as handle:
                json.dump(verdict, handle, indent=2)
        round_ok = checks_ok and judge_ok
        entry["passed"] = round_ok

        if round_ok:
            print_round(round_index, args.max_rounds, report, verdict=verdict, judge_ok=judge_ok)
            ok = True
            stop_reason = "all checks passed" + (" and the vision judge agrees" if verdict and not verdict.get("error") else "")
            history.append(entry)
            break

        if round_index == args.max_rounds:
            print_round(round_index, args.max_rounds, report, verdict=verdict, judge_ok=judge_ok)
            history.append(entry)
            break

        if checks_ok and not judge_ok and fixer_name == "rules":
            stop_reason = "the vision judge says the shape does not match; the rules fixer cannot change the shape"
            print_round(round_index, args.max_rounds, report, fix_reason=stop_reason, verdict=verdict, judge_ok=judge_ok)
            entry["stop"] = stop_reason
            history.append(entry)
            break

        current_sig = signature(report)
        if fixer_name == "rules" and current_sig == last_sig:
            stop_reason = "no progress since the last round"
            print_round(round_index, args.max_rounds, report, fix_reason=stop_reason, verdict=verdict, judge_ok=judge_ok)
            entry["stop"] = stop_reason
            history.append(entry)
            break
        last_sig = current_sig

        if report.get("error"):
            last_line = report["error"].strip().splitlines()[-1] if report["error"].strip() else "error"
            attempt_log.append(f"Round {round_index}: the script raised {last_line}")
        elif checks_ok and not judge_ok:
            attempt_log.append(
                f"Round {round_index}: checks passed, but the vision judge said the model does NOT match the task "
                f"(score {verdict.get('score')}/10): {'; '.join(verdict.get('problems') or [])} "
                f"Fix: {verdict.get('fix') or 'none'}"
            )
        else:
            failed = [k for k, v in report.get("checks", {}).items() if not v]
            layout = report.get("layout") or {}
            layout_note = ""
            if layout:
                layout_note = (
                    f"; z_min={layout.get('z_min')} m, z_max={layout.get('z_max')} m, "
                    f"overlapping part pairs={len(layout.get('overlaps') or [])}"
                )
            attempt_log.append(
                f"Round {round_index}: failed checks {', '.join(failed) or 'none'}{layout_note}; "
                + "; ".join(report.get("warnings", []))
            )

        if verdict and not verdict.get("error") and checks_ok:
            report["judge"] = verdict
        if fixer_name == "llm":
            new_text, fix_desc = llm_fix(current_text, report, llm_cfg, task=args.task, history=attempt_log)
        else:
            new_text, fix_desc = rule_fix(current_text, report, args.target_size)

        if new_text is None:
            stop_reason = fix_desc
            print_round(round_index, args.max_rounds, report, fix_reason=stop_reason, verdict=verdict, judge_ok=judge_ok)
            entry["stop"] = stop_reason
            history.append(entry)
            break

        print_round(round_index, args.max_rounds, report, fix_desc=fix_desc, verdict=verdict, judge_ok=judge_ok)
        entry["fix"] = fix_desc
        history.append(entry)
        current_text = new_text
        with open(fixed_path, "w", encoding="utf-8") as handle:
            handle.write(current_text)

    final_path = os.path.join(out_dir, "final.py")
    shutil.copyfile(fixed_path, final_path)
    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as handle:
        json.dump({"fixer": fixer_name, "judge_model": judge_model or None,
                   "min_score": args.min_score, "task": args.task or None,
                   "start": start_script, "passed": ok,
                   "stop_reason": stop_reason, "rounds": history}, handle, indent=2)

    print(f"Fixer: {fixer_name}")
    if judge_enabled:
        print(f"Judge: {judge_model} (pass score >= {args.min_score})")
    print(f"Result: {'PASS' if ok else 'FAIL'} ({stop_reason})")
    print(f"Final script: {final_path}")
    print(f"History: {os.path.join(out_dir, 'history.json')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
