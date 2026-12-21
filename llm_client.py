"""Minimal OpenAI-compatible chat client and code extractor for the repair loop."""

import http.client
import json
import re
import time
import urllib.error
import urllib.request

NETWORK_ERRORS = (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError)


def extract_code(text, exclude=None):
    """Take the Python code out of a model reply. A block equal to `exclude` is ignored."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    blocks = [block.strip() for block in blocks if block.strip()]
    if exclude:
        wanted = exclude.strip()
        different = [block for block in blocks if block != wanted]
        if different:
            blocks = different
    if blocks:
        code = max(blocks, key=len).strip()
    else:
        code = text.strip()
    if not code:
        return None
    if not re.search(r"^\s*(import|from)\s+\w+", code, re.M):
        return None
    return code + "\n"


def chat_completion(cfg, system_prompt, user_prompt, *, temperature=0.1, max_tokens=4000):
    """One chat completion call. Returns the reply text or raises RuntimeError."""
    if not isinstance(cfg, dict) or not cfg.get("url") or not cfg.get("model"):
        raise RuntimeError("LLM config needs a url and a model")
    url = cfg["url"].rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if cfg.get("key"):
        headers["Authorization"] = f"Bearer {cfg['key']}"
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    data = None
    last_exc = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                raw = response.read(2_000_000).decode("utf-8", errors="replace")
            try:
                data = json.loads(raw)
            except ValueError as exc:
                last_exc = f"reply is not valid JSON: {exc}"
                break
            break
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in (408, 409, 425, 429, 500, 502, 503, 504):
                break
        except NETWORK_ERRORS as exc:
            last_exc = exc
        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))
    if data is None:
        raise RuntimeError(f"LLM endpoint failed: {last_exc}")
    try:
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("reply content is not text")
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"could not read the LLM reply: {exc}") from exc
    return content
