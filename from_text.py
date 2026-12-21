#!/usr/bin/env python3
"""Build a model from a text description: LLM writes the first script, then the loop checks and repairs it.

  BLENDER_AI_LLM_URL=http://localhost:11434/v1 BLENDER_AI_LLM_MODEL=qwen2.5-coder \\
      python3 ai-loop/from_text.py "a red mug with a handle"
  python3 ai-loop/from_text.py "a simple wooden chair" --out ai-loop/out/chair --res 512

Steps:
  1. The LLM gets the description plus the mesh rules and writes a bpy build script.
     Bad replies (no code) are retried. The result is OUT/start.py.
  2. loop.py runs the build, checks the mesh, renders 4 views and repairs the script
     until all checks pass or the loop stops. The description goes to every repair
     prompt, so fixes keep the goal. Every repair prompt also carries the measured
     layout facts (on_ground, upright, connected, floating_parts with move hints).
     With --judge-model the vision judge gets the same layout facts in its prompt,
     so it does not guess ground contact, orientation or floating parts from the images.
Output: OUT/start.py, OUT/round_N/, OUT/final.py, OUT/history.json, OUT/request.txt
Exit code 0: a round passed all checks. Exit code 1: failed or stopped without success.
--json prints one clean JSON summary on stdout; progress lines and the loop output
are written to stderr.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import loop  # noqa: E402

GENERATE_PROMPT = """Write a Blender Python (bpy) build script that creates this 3D model:

{description}

Target size: the largest dimension should be about {target_size} m.
The script must create at least one mesh object. No cameras, no lights.
It should look like the description: right proportions, the main parts, simple materials.
Layout rules: Z is up and the ground plane is Z = 0. The model must stand on the ground (lowest point z_min = 0), the right way up (tabletop/seat at the top, legs/feet at the bottom), and every part must touch the ground or a grounded part (no part floats in the air).
Answer with one fenced ```python code block that contains the complete script and nothing else."""


def _as_text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    return ""


def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _print_json(payload):
    print(json.dumps(_json_safe(payload), indent=2, allow_nan=False))


def slugify(text):
    text = str(text or "")
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:40].strip("-") or "model"


def generate_script(description, cfg, target_size, attempts=3, log=None):
    emit = log or (lambda message: print(message, flush=True))
    prompt = GENERATE_PROMPT.format(description=description, target_size=target_size)
    last_reason = "no reply"
    for attempt in range(1, attempts + 1):
        try:
            reply = loop.chat_completion(cfg, loop.SYSTEM_PROMPT, prompt)
        except RuntimeError as exc:
            last_reason = str(exc)
            emit(f"  attempt {attempt}: {last_reason}")
            continue
        code = loop.extract_code(reply)
        if code is not None:
            return code, None
        last_reason = "the reply had no Python code"
        emit(f"  attempt {attempt}: {last_reason}")
        prompt += "\n\nYour last reply had no valid Python code block. Answer with one ```python code block only."
    return None, last_reason


def write_text_file(path, text):
    """Write a UTF-8 text file. Returns an error message, or None on success."""
    try:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
    except (OSError, UnicodeError, TypeError) as exc:
        return f"could not write {path}: {exc}"
    return None


def json_summary(args, out_dir, cfg, judge_model, *, start_script=None,
                 loop_returncode=None, failed=(), error=None):
    """Build the clean JSON summary printed by --json."""
    failed = list(failed)
    ok = error is None and loop_returncode == 0 and not failed
    model = cfg.get("model", "") if isinstance(cfg, dict) else ""
    return _json_safe({
        "stage": "from_text",
        "description": args.description,
        "out_dir": out_dir,
        "model": model if isinstance(model, str) else str(model),
        "judge_model": judge_model or None,
        "start_script": start_script,
        "loop_returncode": loop_returncode,
        "ok": ok,
        "failed": failed,
        "error": error,
        "message": "completed" if ok else (error or "failed"),
    })


class _FromTextArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main():
    raw_argv = list(sys.argv[1:])
    json_mode = "--json" in raw_argv
    parser = _FromTextArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("description", help="text description of the model")
    parser.add_argument("--out", help="output folder (default: ai-loop/out/text-<slug>)")
    parser.add_argument("--max-rounds", type=int, default=5, help="maximum Blender runs in the repair loop (default 5)")
    parser.add_argument("--target-size", type=float, default=1.0, help="target largest dimension in meters (default 1.0)")
    parser.add_argument("--res", type=int, default=512, help="render resolution")
    parser.add_argument("--samples", type=int, default=16, help="render samples")
    parser.add_argument("--timeout", type=int, default=300, help="Blender timeout per round in seconds")
    parser.add_argument("--llm-url", default="", help="OpenAI-compatible base URL")
    parser.add_argument("--llm-model", default="", help="model id")
    parser.add_argument("--llm-key", default="", help="API key (prefer BLENDER_AI_LLM_KEY env var)")
    parser.add_argument("--judge-url", default="", help="vision model base URL (default: --llm-url or BLENDER_AI_VISION_URL)")
    parser.add_argument("--judge-model", default="", help="vision model id; enables the vision judge (default: BLENDER_AI_VISION_MODEL)")
    parser.add_argument("--judge-key", default="", help="vision model key (default: BLENDER_AI_VISION_KEY)")
    parser.add_argument("--min-score", type=int, default=7, help="vision judge score needed to pass (default 7)")
    parser.add_argument("--json", action="store_true",
                        help="print one clean JSON summary on stdout; progress lines go to stderr")
    try:
        args = parser.parse_args()
    except ValueError as exc:
        if json_mode:
            description = raw_argv[0] if raw_argv and not raw_argv[0].startswith("-") else ""
            _print_json({
                "stage": "from_text", "description": description, "out_dir": "",
                "model": "", "judge_model": None, "start_script": None,
                "loop_returncode": None, "ok": False, "failed": ["config"],
                "error": str(exc), "message": str(exc),
            })
            return 1
        parser.print_usage(sys.stderr)
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    try:
        loop.validate_args(args)
    except SystemExit as exc:
        if json_mode:
            message = str(exc) or "invalid command line arguments"
            out_dir = os.path.abspath(args.out) if args.out else os.path.join(
                HERE, "out", "text-" + slugify(args.description))
            _print_json({
                "stage": "from_text", "description": args.description, "out_dir": out_dir,
                "model": args.llm_model or os.environ.get("BLENDER_AI_LLM_MODEL", ""),
                "judge_model": args.judge_model or os.environ.get("BLENDER_AI_VISION_MODEL", "") or None,
                "start_script": None, "loop_returncode": None, "ok": False,
                "failed": ["config"], "error": message, "message": message,
            })
            return 1
        raise

    def say(message):
        print(message, file=sys.stderr if args.json else sys.stdout, flush=True)

    def fail(out_dir, cfg, judge_model, failed, error, start_script=None, loop_rc=None):
        if args.json:
            print(f"FAIL: {error}", file=sys.stderr, flush=True)
            summary = json_summary(
                args, out_dir, cfg, judge_model, start_script=start_script,
                loop_returncode=loop_rc, failed=failed, error=error,
            )
            _print_json(summary)
        else:
            print(f"FAIL: {error}")
        return 1

    cfg = {
        "url": args.llm_url or os.environ.get("BLENDER_AI_LLM_URL", ""),
        "model": args.llm_model or os.environ.get("BLENDER_AI_LLM_MODEL", ""),
        "key": args.llm_key or os.environ.get("BLENDER_AI_LLM_KEY", ""),
    }
    judge_model = args.judge_model or os.environ.get("BLENDER_AI_VISION_MODEL", "")
    judge_url = args.judge_url or os.environ.get("BLENDER_AI_VISION_URL", "") or cfg["url"]
    judge_key = args.judge_key or os.environ.get("BLENDER_AI_VISION_KEY", "") or cfg["key"]
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(HERE, "out", "text-" + slugify(args.description))

    if not cfg["url"] or not cfg["model"]:
        message = (
            "This mode needs a language model. Set BLENDER_AI_LLM_URL and BLENDER_AI_LLM_MODEL "
            "(or pass --llm-url and --llm-model)."
        )
        if args.json:
            return fail(out_dir, cfg, judge_model, ["config"], message)
        raise SystemExit(message)

    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        message = f"cannot create output folder {out_dir}: {exc}"
        if args.json:
            return fail(out_dir, cfg, judge_model, ["output"], message)
        raise SystemExit(message) from exc

    write_error = write_text_file(os.path.join(out_dir, "request.txt"), args.description + "\n")
    if write_error:
        return fail(out_dir, cfg, judge_model, ["output"], write_error)

    say(f"Description: {args.description}")
    say(f"Model: {cfg['model']} ({cfg['url']})")
    if judge_model:
        say(f"Vision judge: {judge_model} ({judge_url}), pass score >= {args.min_score}")
    else:
        say("Vision judge: off (pass --judge-model to check the look against the description)")
    say("Writing the first script...")
    code, reason = generate_script(args.description, cfg, args.target_size, log=say)
    if code is None:
        return fail(out_dir, cfg, judge_model, ["generate"],
                    f"the model gave no usable script ({reason})")

    start_path = os.path.join(out_dir, "start.py")
    write_error = write_text_file(start_path, code)
    if write_error:
        return fail(out_dir, cfg, judge_model, ["output"], write_error)
    say(f"First script: {start_path}")
    say("Running check and repair loop...")

    cmd = [
        sys.executable, os.path.join(HERE, "loop.py"), start_path,
        "--out", out_dir,
        "--fixer", "llm",
        "--task", args.description,
        "--max-rounds", str(args.max_rounds),
        "--target-size", str(args.target_size),
        "--res", str(args.res),
        "--samples", str(args.samples),
        "--timeout", str(args.timeout),
        "--llm-url", cfg["url"],
        "--llm-model", cfg["model"],
    ]
    if cfg["key"]:
        cmd += ["--llm-key", cfg["key"]]
    if judge_model:
        cmd += ["--judge-url", judge_url, "--judge-model", judge_model,
                "--min-score", str(args.min_score)]
        if judge_key:
            cmd += ["--judge-key", judge_key]
    try:
        if args.json:
            proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
            child_output = _as_text(proc.stdout) + _as_text(proc.stderr)
            if child_output:
                print(child_output, file=sys.stderr, end="" if child_output.endswith("\n") else "\n")
        else:
            proc = subprocess.run(cmd)
    except UnicodeError as exc:
        return fail(out_dir, cfg, judge_model, ["loop"], f"could not decode loop.py output: {exc}",
                    start_script=start_path)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return fail(out_dir, cfg, judge_model, ["loop"], f"could not start loop.py: {exc}",
                    start_script=start_path)

    loop_rc = proc.returncode
    if loop_rc != 0:
        error = f"loop.py exited with code {loop_rc}"
        return fail(out_dir, cfg, judge_model, ["loop"], error,
                    start_script=start_path, loop_rc=loop_rc)
    if args.json:
        summary = json_summary(
            args, out_dir, cfg, judge_model, start_script=start_path, loop_returncode=loop_rc,
        )
        _print_json(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
