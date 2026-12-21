"""Vision judge: let a vision model look at the renders and compare them with the description.

The judge sends the render images (PNG, base64) and the text description to an
OpenAI-compatible chat endpoint with a vision model and asks for a JSON verdict.

Used by loop.py / from_text.py (--judge-model) and usable on its own:

  python3 ai-loop/judge.py "a ceramic mug with a handle" ai-loop/out/text-mug/round_2/renders \\
      --url http://127.0.0.1:8091/v1 --model qwen2.5-vl-7b
"""

import argparse
import base64
import http.client
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request

import cli_util

VESSEL_WORDS = ("cup", "mug", "vase", "bowl", "bottle", "glass", "pot", "jug", "can", "tasse", "becher", "vase", "schüssel", "flasche", "glas", "topf", "kanne")

PNG_MAGIC = cli_util.PNG_MAGIC
PNG_END = cli_util.PNG_END
RETRYABLE_HTTP_CODES = (408, 409, 425, 429, 500, 502, 503, 504)
JUDGE_ATTEMPTS = 5
JUDGE_RETRY_BASE_DELAY = 1.0

JUDGE_PROMPT = """You are a strict 3D model reviewer. You see 4 renders of one 3D model from different angles (front, right, back, iso). You get a text description of what the model should be.

Check if the model matches the described object only:
- Main parts: are all parts that THIS object needs visible from outside? (a table: a flat top AND four legs under it, not hidden inside a block; a mug: a body AND a handle on the side)
- Proportions: a thin part must be thin (a table top is a thin plate, not a tall block). Parts must be where they belong and clearly visible.
- Orientation: the object stands the right way up. A table has the top ABOVE the legs and the legs go down to the floor, not the other way around.
- Shape: only for open vessels (cup, mug, vase, bowl, bottle, glass, pot, jug) the top must be open and the body hollow. A table, a box, a chair or a solid object is NOT hollow, so never ask for a hollow interior there.
- First glance: does it look like the described object?

Do not give credit for hidden or missing parts. A closed solid block is not a table.

Answer with JSON only, no other text:
{"matches": true or false, "score": integer 0 to 10, "problems": ["short problem 1", "short problem 2"], "fix": "one short instruction for the script author"}"""


def layout_facts(layout):
    """Compact geometry facts from a harness layout report (or a fact dict).

    Accepts a full layout report (layout from report.json), a whole report with
    a "layout" key, or an already compact dict with on_ground / upright /
    connected / floating_parts. Returns None when there is nothing to pass on.
    """
    if not isinstance(layout, dict) or not layout:
        return None
    if isinstance(layout.get("layout"), dict):
        layout = layout["layout"]
    support = layout.get("support") if isinstance(layout.get("support"), dict) else {}
    floating = []
    for item in layout.get("floating_parts") or []:
        if isinstance(item, dict):
            name = item.get("name") or ", ".join(item.get("parts") or []) or "part"
            floating.append({
                "name": str(name),
                "gap": item.get("gap"),
                "toward": item.get("toward"),
                "move": str(item.get("move") or ""),
            })
        else:
            floating.append({"name": str(item), "gap": None, "toward": None, "move": ""})
    overlaps = layout.get("overlaps") if isinstance(layout.get("overlaps"), list) else []
    upright = layout["upright"] if "upright" in layout else not bool(support.get("inverted_support"))
    connected = layout["connected"] if "connected" in layout else not floating
    return {
        "on_ground": bool(layout.get("on_ground")),
        "upright": bool(upright),
        "connected": bool(connected),
        "floating_parts": floating,
        "overlap_pairs": len(overlaps),
        "z_min": layout.get("z_min"),
        "z_max": layout.get("z_max"),
    }


def layout_facts_prompt(layout):
    """Text block with measured geometry facts for the judge prompt ('' if none)."""
    facts = layout_facts(layout)
    if facts is None:
        return ""
    lines = [
        "Measured geometry facts from the build check (measured on the real mesh; trust these numbers more than your guess from the image):",
    ]
    z_min = facts.get("z_min")
    z_max = facts.get("z_max")
    if (
        isinstance(z_min, (int, float)) and not isinstance(z_min, bool)
        and isinstance(z_max, (int, float)) and not isinstance(z_max, bool)
        and math.isfinite(z_min) and math.isfinite(z_max)
    ):
        lines.append(
            f"- lowest point z_min = {z_min} m, highest point z_max = {z_max} m (the model must stand on z = 0)"
        )
    if facts["on_ground"]:
        lines.append("- on_ground: yes (the lowest point touches the floor)")
    else:
        lines.append("- on_ground: no (the model floats above the floor or goes below z = 0)")
    if facts["upright"]:
        lines.append("- upright: yes (the model stands the right way up)")
    else:
        lines.append("- upright: no (the model stands upside down: the big flat part is at the bottom, the legs point up)")
    if facts["connected"]:
        lines.append("- connected: yes (every part touches the ground or a grounded part)")
    else:
        parts = []
        for item in facts["floating_parts"]:
            hint = f"{item['name']}"
            if item.get("move"):
                hint += f" ({item['move']})"
            parts.append(hint)
        lines.append(
            "- connected: no (these parts float and touch neither the ground nor a grounded part: "
            + "; ".join(parts) + ")"
        )
    count = int(facts.get("overlap_pairs") or 0)
    lines.append("- overlaps: " + ("no two parts overlap" if count == 0 else f"{count} part pair(s) overlap"))
    lines.append(
        "Do not contradict these facts: if a fact says no, report it as a problem and never claim the opposite. "
        "Use the images for shape and proportions, and these facts for ground contact, orientation and floating parts."
    )
    return "\n".join(lines)


def judge_prompt_for(description, layout=None):
    """Add a vessel note only when the description asks for an open vessel.

    Optional layout: measured layout facts from the harness (or a full report /
    layout report). They go into the system prompt so the judge does not guess
    ground contact, orientation or floating parts from the images.
    """
    text = str(description or "").lower()
    if any(word in text for word in VESSEL_WORDS):
        prompt = JUDGE_PROMPT + "\nFor this object: the body must be open at the top and hollow inside."
    else:
        prompt = JUDGE_PROMPT + "\nFor this object: do NOT ask for a hollow interior or an open top; check the parts, their proportions and the orientation."
    block = layout_facts_prompt(layout)
    if block:
        prompt += "\n\n" + block
    return prompt


def _http_error_message(exc):
    body = ""
    try:
        raw = exc.read(500)
    except Exception as read_exc:
        raw = b""
        _ = read_exc
    if isinstance(raw, bytes):
        body = raw.decode("utf-8", errors="replace")
    elif isinstance(raw, str):
        body = raw
    body = " ".join(body.split())[:500]
    reason = "" if exc.reason is None else str(exc.reason)
    message = f"HTTP {exc.code} {reason}".strip()
    return message + (f": {body}" if body else "")


def _data_url(path):
    with open(path, "rb") as handle:
        raw = handle.read()
    problem = cli_util.png_problem(raw)
    if problem == "empty":
        raise ValueError(f"render file is empty: {path}")
    if problem == "not a PNG":
        raise ValueError(f"render file is not a PNG: {path}")
    if problem:
        raise ValueError(f"render PNG is damaged or truncated: {path}")
    encoded = base64.b64encode(raw).decode("ascii")
    return "data:image/png;base64," + encoded


def _normalize_bool(value):
    """Read a JSON boolean, also accepting the strings 'true' and 'false'."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return bool(value)


def _normalize_score(value):
    """Return a score as an integer in 0..10; invalid values become 0."""
    if isinstance(value, bool) or value is None:
        return 0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(number):
        return 0
    return max(0, min(10, int(round(number))))


def _normalize_problems(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item is not None][:6]
    return [str(value)]


def _normalize_verdict(data):
    if not isinstance(data, dict) or "matches" not in data:
        return None
    return {
        "matches": _normalize_bool(data.get("matches")),
        "score": _normalize_score(data.get("score", 0)),
        "problems": _normalize_problems(data.get("problems"))[:6],
        "fix": str(data.get("fix") or ""),
    }


def _strip_trailing_commas(text):
    return re.sub(r",(\s*[}\]])", r"\1", text)


def parse_verdict(text):
    """Find the JSON verdict in a model reply.

    Tries JSONDecoder.raw_decode on every '{' in the text, so nested braces
    (inside a "fix" or "problems" string, or in extra nested fields), markdown
    code fences and text around the verdict do not cut the JSON short. The
    last valid object that has a "matches" key wins. As a fallback, fenced
    or raw JSON with trailing commas is accepted. Scores are clamped to 0..10.
    """
    if not isinstance(text, str) or not text:
        return None
    decoder = json.JSONDecoder()
    verdict = None
    start = 0
    while True:
        pos = text.find("{", start)
        if pos < 0:
            break
        start = pos + 1
        try:
            data, _end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            continue
        candidate = _normalize_verdict(data)
        if candidate is not None:
            verdict = candidate
    if verdict is not None:
        return verdict
    candidates = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    if "{" in text and "}" in text:
        candidates.append(text[text.find("{"):text.rfind("}") + 1])
    for block in candidates:
        try:
            data = json.loads(_strip_trailing_commas(block))
        except json.JSONDecodeError:
            continue
        candidate = _normalize_verdict(data)
        if candidate is not None:
            verdict = candidate
    return verdict


def judge_renders(description, render_paths, url, model, key="", timeout=180, layout=None):
    """Ask the vision model about the renders.

    Returns {"matches": bool, "score": int, "problems": [...], "fix": str, "model": str, "error": None}
    or {"error": "..."} when the judge could not run.
    """
    if not render_paths:
        return {"error": "no renders to judge"}
    try:
        render_paths = list(render_paths)
    except TypeError:
        return {"error": "render paths must be a list of files"}
    if not isinstance(url, str) or not url.strip() or not isinstance(model, str) or not model.strip():
        return {"error": "judge needs a url and a model"}
    description = str(description or "")
    endpoint = url.strip().rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    for raw_path in render_paths:
        try:
            os.fspath(raw_path)
        except TypeError as exc:
            return {"error": f"could not read render: {exc}"}
    content = [
        {"type": "text", "text": "Description of the 3D model:\n" + description + "\n\nRenders in order: " + ", ".join(os.path.basename(os.fspath(p)) for p in render_paths)},
    ]
    for path in render_paths:
        try:
            image_url = _data_url(path)
        except (OSError, TypeError, ValueError) as exc:
            return {"error": f"could not read render: {exc}"}
        content.append({"type": "image_url", "image_url": {"url": image_url}})
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": judge_prompt_for(description, layout=layout)},
            {"role": "user", "content": content},
        ],
        "temperature": 0.0,
        "max_tokens": 500,
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(
        endpoint, data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers=headers, method="POST",
    )
    last_error = "judge endpoint failed: unknown error"
    for attempt in range(JUDGE_ATTEMPTS):
        retry_delay = None
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = cli_util.decode_json(
                    response.read(4_000_000).decode("utf-8", errors="replace")
                )
            reply = data["choices"][0]["message"]["content"]
            if not isinstance(reply, str):
                last_error = "judge reply has no text"
            elif not reply.strip():
                last_error = "judge reply is empty"
            else:
                verdict = parse_verdict(reply)
                if verdict is not None:
                    verdict["model"] = model.strip()
                    verdict["error"] = None
                    return verdict
                last_error = "judge reply had no JSON verdict: " + reply[:200]
        except urllib.error.HTTPError as exc:
            retry_delay = cli_util.retry_after_seconds(exc)
            last_error = "judge endpoint failed: " + _http_error_message(exc)
            if exc.code not in RETRYABLE_HTTP_CODES:
                return {"error": last_error}
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            last_error = f"judge endpoint failed: {exc}"
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            last_error = f"could not read judge reply: {exc}"
        if attempt < JUDGE_ATTEMPTS - 1:
            delay = retry_delay if retry_delay is not None else JUDGE_RETRY_BASE_DELAY * (attempt + 1)
            if delay > 0:
                time.sleep(delay)
    return {"error": last_error}


def read_report_file(path):
    """Read a report strictly as UTF-8 JSON object. Returns (data, None) or (None, error)."""
    try:
        data = cli_util.read_utf8_json(path, require_object=True)
    except OSError as exc:
        return None, f"could not read report: {exc}"
    except ValueError as exc:
        message = str(exc)
        if message.startswith("must be"):
            return None, "report " + message
        if message.startswith("contains non-finite"):
            return None, "report " + message
        return None, "report is " + message
    return data, None


def json_summary(*, description, renders_dir, model, verdict=None, error=None,
                 failed=(), render_count=0):
    """Build the clean JSON summary printed by --json."""
    verdict = verdict if isinstance(verdict, dict) else {}
    failed = list(failed or [])
    if error is None and verdict.get("error"):
        error = str(verdict["error"])
    ok = error is None
    summary = {
        "stage": "judge",
        "ok": ok,
        "description": description,
        "renders_dir": renders_dir,
        "render_count": render_count,
        "model": model or None,
        "failed": failed,
        "error": error,
        "message": "PASS" if ok else (error or "FAIL"),
        "matches": verdict.get("matches"),
        "score": verdict.get("score"),
        "problems": verdict.get("problems") if isinstance(verdict.get("problems"), list) else [],
        "fix": verdict.get("fix") if isinstance(verdict.get("fix"), str) else "",
    }
    if verdict:
        summary["verdict"] = verdict
    return cli_util._json_safe(summary)


class _JudgeArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main():
    raw_argv = list(sys.argv[1:])
    json_mode = "--json" in raw_argv
    parser = _JudgeArgumentParser(description="Ask a vision model if renders match a description.")
    parser.add_argument("description")
    parser.add_argument("renders", help="folder with front.png, right.png, back.png, iso.png")
    parser.add_argument("--url", default=os.environ.get("BLENDER_AI_VISION_URL", ""))
    parser.add_argument("--model", default=os.environ.get("BLENDER_AI_VISION_MODEL", ""))
    parser.add_argument("--key", default=os.environ.get("BLENDER_AI_VISION_KEY", ""))
    parser.add_argument("--report", default="", help="optional report.json; its layout facts go into the judge prompt")
    parser.add_argument("--json", action="store_true",
                        help="print one clean JSON summary on stdout; errors stay valid JSON with exit 1")
    try:
        args = parser.parse_args()
    except ValueError as exc:
        if json_mode:
            description = raw_argv[0] if raw_argv and not raw_argv[0].startswith("-") else ""
            renders_dir = raw_argv[1] if len(raw_argv) > 1 and not raw_argv[1].startswith("-") else ""
            summary = json_summary(
                description=description, renders_dir=renders_dir,
                model=os.environ.get("BLENDER_AI_VISION_MODEL", ""),
                error=str(exc), failed=["config"],
            )
            cli_util.print_json(summary)
            return 1
        parser.print_usage(sys.stderr)
        parser.exit(2, f"{parser.prog}: error: {exc}\n")

    def fail(message, failed=()):
        if args.json:
            summary = json_summary(
                description=args.description, renders_dir=args.renders,
                model=args.model, error=message, failed=failed,
            )
            cli_util.print_json(summary)
        else:
            cli_util.print_json({"error": message})
        return 1

    layout = None
    if args.report:
        data, error = read_report_file(args.report)
        if error:
            return fail(error, ["report"])
        if "layout" in data:
            layout_value = data.get("layout")
            if isinstance(layout_value, dict):
                layout = layout_value
            elif layout_value is not None:
                return fail("report field 'layout' must be a JSON object", ["report"])
        else:
            layout = data
    if not args.url or not args.model:
        return fail(
            "Set --url and --model (or BLENDER_AI_VISION_URL and BLENDER_AI_VISION_MODEL).",
            ["config"],
        )
    if not os.path.isdir(args.renders):
        return fail(f"renders folder not found: {args.renders}", ["renders"])
    expected = ["front.png", "right.png", "back.png", "iso.png"]
    renders = [os.path.join(args.renders, name) for name in expected]
    missing = [name for name, path in zip(expected, renders) if not os.path.isfile(path)]
    if missing:
        return fail("missing render files: " + ", ".join(missing), ["renders"])
    verdict = judge_renders(args.description, renders, args.url, args.model, args.key, layout=layout)
    failed = []
    if verdict.get("error"):
        failed = ["renders"] if "render" in str(verdict["error"]).lower() else ["judge"]
    if args.json:
        summary = json_summary(
            description=args.description, renders_dir=args.renders, model=args.model,
            verdict=verdict, failed=failed, render_count=len(renders),
        )
        cli_util.print_json(summary)
    else:
        cli_util.print_json(verdict)
    return 0 if verdict.get("error") is None else 1


if __name__ == "__main__":
    sys.exit(main())
