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
"""

import argparse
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


def slugify(text):
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:40].strip("-") or "model"


def generate_script(description, cfg, target_size, attempts=3):
    prompt = GENERATE_PROMPT.format(description=description, target_size=target_size)
    last_reason = "no reply"
    for attempt in range(1, attempts + 1):
        try:
            reply = loop.chat_completion(cfg, loop.SYSTEM_PROMPT, prompt)
        except RuntimeError as exc:
            last_reason = str(exc)
            print(f"  attempt {attempt}: {last_reason}", flush=True)
            continue
        code = loop.extract_code(reply)
        if code is not None:
            return code, None
        last_reason = "the reply had no Python code"
        print(f"  attempt {attempt}: {last_reason}", flush=True)
        prompt += "\n\nYour last reply had no valid Python code block. Answer with one ```python code block only."
    return None, last_reason


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    args = parser.parse_args()
    loop.validate_args(args)

    cfg = {
        "url": args.llm_url or os.environ.get("BLENDER_AI_LLM_URL", ""),
        "model": args.llm_model or os.environ.get("BLENDER_AI_LLM_MODEL", ""),
        "key": args.llm_key or os.environ.get("BLENDER_AI_LLM_KEY", ""),
    }
    if not cfg["url"] or not cfg["model"]:
        raise SystemExit(
            "This mode needs a language model. Set BLENDER_AI_LLM_URL and BLENDER_AI_LLM_MODEL "
            "(or pass --llm-url and --llm-model)."
        )

    out_dir = os.path.abspath(args.out) if args.out else os.path.join(HERE, "out", "text-" + slugify(args.description))
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        raise SystemExit(f"cannot create output folder {out_dir}: {exc}") from exc
    with open(os.path.join(out_dir, "request.txt"), "w", encoding="utf-8") as handle:
        handle.write(args.description + "\n")

    judge_model = args.judge_model or os.environ.get("BLENDER_AI_VISION_MODEL", "")
    judge_url = args.judge_url or os.environ.get("BLENDER_AI_VISION_URL", "") or cfg["url"]
    judge_key = args.judge_key or os.environ.get("BLENDER_AI_VISION_KEY", "") or cfg["key"]

    print(f"Description: {args.description}")
    print(f"Model: {cfg['model']} ({cfg['url']})")
    if judge_model:
        print(f"Vision judge: {judge_model} ({judge_url}), pass score >= {args.min_score}")
    else:
        print("Vision judge: off (pass --judge-model to check the look against the description)")
    sys.stdout.flush()
    print("Writing the first script...", flush=True)
    code, reason = generate_script(args.description, cfg, args.target_size)
    if code is None:
        print(f"FAIL: the model gave no usable script ({reason}).")
        return 1

    start_path = os.path.join(out_dir, "start.py")
    with open(start_path, "w", encoding="utf-8") as handle:
        handle.write(code)
    print(f"First script: {start_path}", flush=True)
    print("Running check and repair loop...", flush=True)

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
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
