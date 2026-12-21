#!/usr/bin/env python3
"""Automatic repair loop: run a build script, check it, fix it, run again.

  python3 ai-loop/loop.py ai-loop/example_open_plate.py
  python3 ai-loop/loop.py my_model.py --max-rounds 6 --fixer rules
  python3 ai-loop/loop.py my_model.py --json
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
--json prints one clean JSON summary on stdout; progress lines go to stderr.
Output: ai-loop/out/<script name>-loop/
  round_1/ ... round_N/   build.py, report.json, renders/, scene.blend
  final.py                the last script that passed all checks (or the last try)
  history.json            one entry per round
Exit code 0: a round passed all checks and the artifacts were written.
Exit code 1: stopped without success, or a report/history/final write failed.

Helper modules (re-exported here for existing callers):
  rules_fixer.py      deterministic rules fixer and its state block
  repair_prompts.py   system prompt and repair prompt formatting
  llm_client.py       chat completion client and code extractor
  report_utils.py     pass/signature helpers and round printing
"""

import argparse
import os
import re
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

_as_text = cli_util._as_text
_json_safe = cli_util._json_safe
_print_json = cli_util.print_json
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
DEFAULT_KEEP_ROUNDS = 10
ROUND_DIR_RE = re.compile(r"^round_(\d+)$")


def validate_args(args):
    """Reject out-of-range CLI values with a clear message."""
    cli_util.require_positive(args, ("max_rounds", "timeout", "res", "samples", "target_size"))
    if hasattr(args, "keep_rounds"):
        cli_util.require_positive(args, ("keep_rounds",))
    cli_util.require_range(args, "min_score", 1, 10)


def _round_dirs(out_dir):
    entries = []
    try:
        names = os.listdir(out_dir)
    except OSError:
        return entries
    for name in names:
        match = ROUND_DIR_RE.match(name)
        if not match:
            continue
        path = os.path.join(out_dir, name)
        if not os.path.isdir(path) or os.path.islink(path):
            continue
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0.0
        entries.append((mtime, int(match.group(1)), path))
    entries.sort()
    return entries


def prune_round_dirs(out_dir, keep_rounds, protect=()):
    """Delete the oldest round_* folders until at most keep_rounds remain.

    Protected round numbers are never deleted. Returns the removed paths.
    """
    try:
        keep = int(keep_rounds)
    except (TypeError, ValueError, OverflowError):
        return []
    if keep < 1:
        return []
    protected = set()
    for value in protect or ():
        try:
            protected.add(int(value))
        except (TypeError, ValueError, OverflowError):
            continue
    entries = _round_dirs(out_dir)
    remove_count = max(0, len(entries) - keep)
    removable = [(index, path) for _mtime, index, path in entries if index not in protected]
    removed = []
    for _index, path in removable[:remove_count]:
        try:
            shutil.rmtree(path)
            removed.append(path)
        except OSError:
            pass
    return removed


def read_text_file(path):
    """Read a UTF-8 start script. Returns (text, None) or (None, error message)."""
    try:
        return cli_util.read_utf8_text(path), None
    except (OSError, UnicodeError) as exc:
        return None, f"cannot read start script {path}: {exc}"


def write_text_file(path, text):
    """Write a UTF-8 text file. Returns an error message, or None on success."""
    try:
        cli_util.write_utf8_text(path, text)
    except (OSError, UnicodeError, TypeError) as exc:
        return f"could not write {path}: {exc}"
    return None


def write_json_file(path, data):
    """Write strict indented JSON. Returns an error message, or None on success."""
    try:
        cli_util.write_utf8_json(path, data, indent=2, sanitize=True)
    except (OSError, TypeError, ValueError, UnicodeError) as exc:
        return f"could not write {path}: {exc}"
    return None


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


def json_summary(*, script, out_dir, fixer=None, judge_model=None, passed_flag=False,
                 stop_reason="", rounds=(), checks=None, warnings=None, final_path=None,
                 history_path=None, failed=(), error=None):
    """Build the clean JSON summary printed by --json."""
    failed = list(failed or [])
    ok = bool(passed_flag) and error is None
    count = len(rounds) if isinstance(rounds, (list, tuple)) else 0
    return _json_safe({
        "stage": "loop",
        "script": script,
        "out_dir": out_dir,
        "fixer": fixer,
        "judge_model": judge_model or None,
        "ok": ok,
        "passed": bool(passed_flag),
        "stop_reason": stop_reason,
        "rounds": count,
        "failed": failed,
        "checks": checks if isinstance(checks, dict) else {},
        "warnings": warnings if isinstance(warnings, list) else [],
        "final_script": final_path,
        "history": history_path,
        "error": error,
        "message": "PASS" if ok else (error or stop_reason or "FAIL"),
    })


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
    round_script = os.path.join(round_dir, "build.py")
    try:
        os.makedirs(round_dir, exist_ok=True)
        shutil.copyfile(start_script, round_script)
    except OSError as exc:
        _print_json(_preflight_error(start_script, out_dir, f"cannot prepare preflight: {exc}"))
        return 1
    report = run_round(round_script, round_dir, args)
    summary = geometry_diag.preflight_report(report)
    summary["script"] = start_script
    summary["out_dir"] = out_dir
    summary["blender_returncode"] = None
    _print_json(summary)
    return 0 if summary["ok"] else 1


def run_round(script_path, round_dir, args):
    cmd = [
        sys.executable, RUN, script_path,
        "--out", round_dir,
        "--res", str(args.res),
        "--samples", str(args.samples),
        "--timeout", str(args.timeout),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    except OSError as exc:
        return {"ok": False, "error": f"could not start run.py: {exc}",
                "checks": {}, "warnings": [], "objects": [], "renders": []}
    report_path = os.path.join(round_dir, "report.json")
    report = None
    if os.path.exists(report_path):
        try:
            report = cli_util.read_utf8_json(report_path, require_object=True)
        except (OSError, ValueError):
            report = None
    if report is None:
        tail = (_as_text(proc.stdout) + "\n" + _as_text(proc.stderr)).strip()[-1500:]
        return {"ok": False, "error": "Blender run failed without a report:\n" + tail,
                "checks": {}, "warnings": [], "objects": [], "renders": []}
    return report


class _LoopArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _timeout_error(report):
    if not isinstance(report, dict):
        return None
    text = str(report.get("error") or "").strip()
    if "timed out" not in text.lower():
        return None
    marker = "Blender timed out"
    index = text.find(marker)
    if index >= 0:
        tail = text[index:]
        for separator in ('"', "\n"):
            if separator in tail:
                tail = tail.split(separator, 1)[0]
        return tail.strip() or marker
    return marker


def main():
    raw_argv = list(sys.argv[1:])
    json_mode = "--json" in raw_argv
    diagnose_mode = "--diagnose-only" in raw_argv
    parser = _LoopArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script", help="Blender bpy build script to start from")
    parser.add_argument("--out", help="output folder (default: ai-loop/out/<script name>-loop)")
    parser.add_argument("--max-rounds", type=int, default=5, help="maximum Blender runs (default 5)")
    parser.add_argument("--keep-rounds", "--keep", dest="keep_rounds", type=int, default=DEFAULT_KEEP_ROUNDS,
                        help="maximum round folders kept in the output folder; oldest are removed (default 10)")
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
    parser.add_argument("--json", action="store_true",
                        help="print one clean JSON summary on stdout; progress lines go to stderr")
    try:
        args = parser.parse_args()
    except ValueError as exc:
        if json_mode:
            script = os.path.abspath(raw_argv[0]) if raw_argv and not raw_argv[0].startswith("-") else ""
            if diagnose_mode:
                _print_json(_preflight_error(script, "", str(exc)))
            else:
                _print_json(json_summary(script=script, out_dir="", failed=["config"], error=str(exc)))
            return 1
        parser.print_usage(sys.stderr)
        parser.exit(2, f"{parser.prog}: error: {exc}\n")

    start_script = os.path.abspath(args.script)
    stem = os.path.splitext(os.path.basename(start_script))[0]
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(HERE, "out", stem + "-loop")
    progress_stream = sys.stderr if args.json else sys.stdout
    try:
        validate_args(args)
    except SystemExit as exc:
        message = str(exc) or "invalid command line arguments"
        if json_mode:
            if diagnose_mode:
                _print_json(_preflight_error(start_script, out_dir, message))
            else:
                _print_json(json_summary(script=start_script, out_dir=out_dir, failed=["config"], error=message))
            return 1
        raise

    def say(message):
        print(message, file=progress_stream, flush=True)

    def fail(message, failed=(), *, fixer=None, judge_model=None, stop_reason="",
             rounds=(), final_path=None, history_path=None, passed_ok=False):
        if args.json:
            _print_json(json_summary(
                script=start_script, out_dir=out_dir, fixer=fixer, judge_model=judge_model,
                passed_flag=passed_ok, stop_reason=stop_reason, rounds=rounds,
                final_path=final_path, history_path=history_path, failed=failed, error=message,
            ))
        else:
            print(f"FAIL: {message}", flush=True)
        return 1

    if not os.path.exists(start_script):
        message = f"build script not found: {start_script}"
        if args.diagnose_only:
            _print_json(_preflight_error(start_script, out_dir, message))
            return 1
        if args.json:
            return fail(message, ["input"])
        raise SystemExit(message)
    if args.diagnose_only:
        return diagnose_only(args, start_script)
    try:
        fixer_name, llm_cfg = pick_fixer(args)
    except SystemExit as exc:
        if args.json:
            return fail(str(exc), ["config"])
        raise

    judge_model = args.judge_model or os.environ.get("BLENDER_AI_VISION_MODEL", "")
    judge_url = args.judge_url or os.environ.get("BLENDER_AI_VISION_URL", "")
    if judge_model and not judge_url and llm_cfg:
        judge_url = llm_cfg["url"]
    if judge_model and not judge_url:
        message = "--judge-model needs --judge-url or BLENDER_AI_VISION_URL (or --llm-url)."
        if args.json:
            return fail(message, ["config"], fixer=fixer_name, judge_model=judge_model)
        raise SystemExit(message)
    judge_key = args.judge_key or os.environ.get("BLENDER_AI_VISION_KEY", "") or (llm_cfg or {}).get("key", "")
    judge_enabled = bool(judge_model)
    if judge_enabled and not args.task:
        message = "The vision judge needs a task description: pass --task \"...\"."
        if args.json:
            return fail(message, ["config"], fixer=fixer_name, judge_model=judge_model)
        raise SystemExit(message)

    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        message = f"cannot create output folder {out_dir}: {exc}"
        if args.json:
            return fail(message, ["output"], fixer=fixer_name, judge_model=judge_model)
        raise SystemExit(message) from exc

    history_path = os.path.join(out_dir, "history.json")
    final_path = os.path.join(out_dir, "final.py")
    for stale_path in (history_path, final_path):
        try:
            if os.path.exists(stale_path):
                os.remove(stale_path)
        except OSError as exc:
            message = f"cannot replace {stale_path}: {exc}"
            if args.json:
                return fail(message, ["output"], fixer=fixer_name, judge_model=judge_model)
            raise SystemExit(message) from exc

    current_text, read_error = read_text_file(start_script)
    if read_error:
        return fail(read_error, ["input"], fixer=fixer_name, judge_model=judge_model)
    fixed_path = os.path.join(out_dir, "current.py")
    write_error = write_text_file(fixed_path, current_text)
    if write_error:
        return fail(write_error, ["output"], fixer=fixer_name, judge_model=judge_model)

    history = []
    attempt_log = []
    last_sig = None
    ok = False
    stop_reason = "maximum rounds reached"
    last_report = None
    last_checks_ok = False
    last_judge_ok = True
    failure_error = None

    last_round_index = None
    for round_index in range(1, args.max_rounds + 1):
        prune_round_dirs(out_dir, args.keep_rounds)
        last_round_index = round_index
        round_dir = os.path.join(out_dir, f"round_{round_index}")
        try:
            os.makedirs(round_dir, exist_ok=True)
        except OSError as exc:
            return fail(f"cannot create folder {round_dir}: {exc}", ["output"],
                        fixer=fixer_name, judge_model=judge_model, stop_reason=stop_reason,
                        rounds=history, final_path=final_path, history_path=history_path)
        round_script = os.path.join(round_dir, "build.py")
        write_error = write_text_file(round_script, current_text)
        if write_error:
            return fail(write_error, ["output"], fixer=fixer_name, judge_model=judge_model,
                        stop_reason=stop_reason, rounds=history,
                        final_path=final_path, history_path=history_path)

        report = run_round(round_script, round_dir, args)
        last_report = report
        checks_ok = passed(report)
        last_checks_ok = checks_ok
        report_checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
        report_warnings = report.get("warnings") if isinstance(report.get("warnings"), list) else []
        entry = {
            "round": round_index,
            "passed": False,
            "checks": report_checks,
            "warnings": report_warnings,
            "error": report.get("error"),
            "dimensions": report.get("dimensions", []),
            "renders": report.get("renders", []),
            "judge": None,
            "fix": None,
            "stop": None,
        }

        timeout_error = _timeout_error(report)
        if timeout_error:
            stop_reason = "Blender timed out"
            failure_error = timeout_error
            entry["stop"] = stop_reason
            print_round(round_index, args.max_rounds, report, fix_reason=stop_reason, stream=progress_stream)
            history.append(entry)
            break

        verdict = None
        judge_ok = True
        if checks_ok and judge_enabled:
            verdict = judge_mod.judge_renders(
                args.task, report.get("renders", []), judge_url, judge_model, judge_key,
                layout=report.get("layout"),
            )
            if not isinstance(verdict, dict):
                verdict = {"error": "judge returned a non-object reply"}
            entry["judge"] = verdict
            if not verdict.get("error"):
                try:
                    score = int(verdict.get("score") or 0)
                except (TypeError, ValueError):
                    score = 0
                judge_ok = bool(verdict.get("matches")) and score >= args.min_score
            judge_write_error = write_json_file(os.path.join(round_dir, "judge.json"), verdict)
            if judge_write_error:
                return fail(judge_write_error, ["output"], fixer=fixer_name, judge_model=judge_model,
                            stop_reason=stop_reason, rounds=history,
                            final_path=final_path, history_path=history_path)
        last_judge_ok = judge_ok
        round_ok = checks_ok and judge_ok
        entry["passed"] = round_ok

        if round_ok:
            print_round(round_index, args.max_rounds, report, verdict=verdict, judge_ok=judge_ok,
                        stream=progress_stream)
            ok = True
            stop_reason = "all checks passed" + (" and the vision judge agrees" if verdict and not verdict.get("error") else "")
            history.append(entry)
            break

        if round_index == args.max_rounds:
            print_round(round_index, args.max_rounds, report, verdict=verdict, judge_ok=judge_ok,
                        stream=progress_stream)
            history.append(entry)
            break

        if checks_ok and not judge_ok and fixer_name == "rules":
            stop_reason = "the vision judge says the shape does not match; the rules fixer cannot change the shape"
            print_round(round_index, args.max_rounds, report, fix_reason=stop_reason, verdict=verdict,
                        judge_ok=judge_ok, stream=progress_stream)
            entry["stop"] = stop_reason
            history.append(entry)
            break

        current_sig = signature(report)
        if fixer_name == "rules" and current_sig == last_sig:
            stop_reason = "no progress since the last round"
            print_round(round_index, args.max_rounds, report, fix_reason=stop_reason, verdict=verdict,
                        judge_ok=judge_ok, stream=progress_stream)
            entry["stop"] = stop_reason
            history.append(entry)
            break
        last_sig = current_sig

        if report.get("error"):
            error_text = str(report["error"]).strip()
            last_line = error_text.splitlines()[-1] if error_text else "error"
            attempt_log.append(f"Round {round_index}: the script raised {last_line}")
        elif checks_ok and not judge_ok:
            problems = verdict.get("problems") if isinstance(verdict, dict) else None
            if not isinstance(problems, (list, tuple)):
                problems = []
            attempt_log.append(
                f"Round {round_index}: checks passed, but the vision judge said the model does NOT match the task "
                f"(score {verdict.get('score')}/10): {'; '.join(str(item) for item in problems)} "
                f"Fix: {verdict.get('fix') or 'none'}"
            )
        else:
            failed_checks = [str(name) for name, value in report_checks.items() if not value]
            layout = report.get("layout") if isinstance(report.get("layout"), dict) else {}
            layout_note = ""
            if layout:
                overlaps = layout.get("overlaps")
                overlap_count = len(overlaps) if isinstance(overlaps, (list, tuple)) else 0
                layout_note = (
                    f"; z_min={layout.get('z_min')} m, z_max={layout.get('z_max')} m, "
                    f"overlapping part pairs={overlap_count}"
                )
            warning_text = "; ".join(str(item) for item in report_warnings)
            attempt_log.append(
                f"Round {round_index}: failed checks {', '.join(failed_checks) or 'none'}{layout_note}; "
                + warning_text
            )

        if isinstance(verdict, dict) and not verdict.get("error") and checks_ok:
            report["judge"] = verdict
        if fixer_name == "llm":
            new_text, fix_desc = llm_fix(current_text, report, llm_cfg, task=args.task, history=attempt_log)
        else:
            new_text, fix_desc = rule_fix(current_text, report, args.target_size)

        if new_text is None:
            stop_reason = fix_desc
            print_round(round_index, args.max_rounds, report, fix_reason=stop_reason, verdict=verdict,
                        judge_ok=judge_ok, stream=progress_stream)
            entry["stop"] = stop_reason
            history.append(entry)
            break

        print_round(round_index, args.max_rounds, report, fix_desc=fix_desc, verdict=verdict,
                    judge_ok=judge_ok, stream=progress_stream)
        entry["fix"] = fix_desc
        history.append(entry)
        current_text = new_text
        write_error = write_text_file(fixed_path, current_text)
        if write_error:
            return fail(write_error, ["output"], fixer=fixer_name, judge_model=judge_model,
                        stop_reason=stop_reason, rounds=history,
                        final_path=final_path, history_path=history_path)

    if last_round_index is not None:
        prune_round_dirs(out_dir, args.keep_rounds, protect={last_round_index})
    history_payload = {
        "fixer": fixer_name, "judge_model": judge_model or None,
        "min_score": args.min_score, "task": args.task or None,
        "start": start_script, "passed": ok,
        "stop_reason": stop_reason, "rounds": history,
    }
    artifact_errors = []
    error = write_text_file(final_path, current_text)
    if error:
        artifact_errors.append(error)
    error = write_json_file(history_path, history_payload)
    if error:
        artifact_errors.append(error)
    artifact_error = "; ".join(artifact_errors) if artifact_errors else None
    result_ok = ok and artifact_error is None and failure_error is None

    last_checks = last_report.get("checks") if isinstance(last_report, dict) and isinstance(last_report.get("checks"), dict) else {}
    last_warnings = last_report.get("warnings") if isinstance(last_report, dict) and isinstance(last_report.get("warnings"), list) else []
    failed = []
    if not ok or artifact_error:
        if isinstance(last_report, dict) and last_report.get("error") and not last_checks:
            failed = ["build"]
        else:
            failed = [name for name, value in last_checks.items() if not value]
        if last_checks_ok and not last_judge_ok and "judge" not in failed:
            failed.append("judge")
        if artifact_error and "output" not in failed:
            failed.append("output")

    say(f"Fixer: {fixer_name}")
    if judge_enabled:
        say(f"Judge: {judge_model} (pass score >= {args.min_score})")
    say(f"Result: {'PASS' if result_ok else 'FAIL'} ({stop_reason})")
    say(f"Final script: {final_path}")
    say(f"History: {history_path}")
    if artifact_error:
        say(f"FAIL: {artifact_error}")
    summary = json_summary(
        script=start_script, out_dir=out_dir, fixer=fixer_name, judge_model=judge_model,
        passed_flag=ok, stop_reason=stop_reason, rounds=history, checks=last_checks,
        warnings=last_warnings, final_path=final_path, history_path=history_path,
        failed=failed, error=artifact_error or failure_error,
    )
    if args.json:
        _print_json(summary)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
