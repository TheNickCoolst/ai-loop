"""Vision judge: let a vision model look at the renders and compare them with the description.

The judge sends the render images (PNG, base64) and the text description to an
OpenAI-compatible chat endpoint with a vision model and asks for a JSON verdict.

Used by loop.py / from_text.py (--judge-model) and usable on its own:

  python3 ai-loop/judge.py "a ceramic mug with a handle" ai-loop/out/text-mug/round_2/renders \\
      --url http://127.0.0.1:8091/v1 --model qwen2.5-vl-7b
"""

import argparse
import base64
import json
import os
import re
import sys
import urllib.error
import urllib.request

VESSEL_WORDS = ("cup", "mug", "vase", "bowl", "bottle", "glass", "pot", "jug", "can", "tasse", "becher", "vase", "schüssel", "flasche", "glas", "topf", "kanne")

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


def judge_prompt_for(description):
    """Add a vessel note only when the description asks for an open vessel."""
    text = (description or "").lower()
    if any(word in text for word in VESSEL_WORDS):
        return JUDGE_PROMPT + "\nFor this object: the body must be open at the top and hollow inside."
    return JUDGE_PROMPT + "\nFor this object: do NOT ask for a hollow interior or an open top; check the parts, their proportions and the orientation."


def _data_url(path):
    with open(path, "rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("ascii")
    return "data:image/png;base64," + encoded


def parse_verdict(text):
    """Find the JSON verdict in a model reply."""
    if not text:
        return None
    candidates = re.findall(r"\{.*?\}", text, re.S)
    for chunk in reversed(candidates):
        try:
            data = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "matches" in data:
            return {
                "matches": bool(data.get("matches")),
                "score": data.get("score", 0),
                "problems": [str(p) for p in (data.get("problems") or [])][:6],
                "fix": str(data.get("fix") or ""),
            }
    return None


def judge_renders(description, render_paths, url, model, key="", timeout=180):
    """Ask the vision model about the renders.

    Returns {"matches": bool, "score": int, "problems": [...], "fix": str, "model": str, "error": None}
    or {"error": "..."} when the judge could not run.
    """
    if not render_paths:
        return {"error": "no renders to judge"}
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    content = [
        {"type": "text", "text": "Description of the 3D model:\n" + description + "\n\nRenders in order: " + ", ".join(os.path.basename(p) for p in render_paths)},
    ]
    for path in render_paths:
        content.append({"type": "image_url", "image_url": {"url": _data_url(path)}})
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": judge_prompt_for(description)},
            {"role": "user", "content": content},
        ],
        "temperature": 0.0,
        "max_tokens": 500,
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(
        endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read(4_000_000).decode("utf-8", errors="replace"))
        reply = data["choices"][0]["message"]["content"]
        if not isinstance(reply, str):
            return {"error": "judge reply has no text"}
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        return {"error": f"judge endpoint failed: {exc}"}
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        return {"error": f"could not read judge reply: {exc}"}
    verdict = parse_verdict(reply)
    if verdict is None:
        return {"error": "judge reply had no JSON verdict: " + reply[:200]}
    verdict["model"] = model
    verdict["error"] = None
    return verdict


def main():
    parser = argparse.ArgumentParser(description="Ask a vision model if renders match a description.")
    parser.add_argument("description")
    parser.add_argument("renders", help="folder with front.png, right.png, back.png, iso.png")
    parser.add_argument("--url", default=os.environ.get("BLENDER_AI_VISION_URL", ""))
    parser.add_argument("--model", default=os.environ.get("BLENDER_AI_VISION_MODEL", ""))
    parser.add_argument("--key", default=os.environ.get("BLENDER_AI_VISION_KEY", ""))
    args = parser.parse_args()
    if not args.url or not args.model:
        raise SystemExit("Set --url and --model (or BLENDER_AI_VISION_URL and BLENDER_AI_VISION_MODEL).")
    renders = [os.path.join(args.renders, name + ".png") for name in ("front", "right", "back", "iso")]
    renders = [path for path in renders if os.path.exists(path)]
    verdict = judge_renders(args.description, renders, args.url, args.model, args.key)
    print(json.dumps(verdict, indent=2))
    return 0 if verdict.get("error") is None else 1


if __name__ == "__main__":
    sys.exit(main())
