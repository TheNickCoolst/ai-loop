"""Minimal OpenAI-compatible chat client and code extractor for the repair loop."""

import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import cli_util

NETWORK_ERRORS = (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError)
MAX_REPLY_BYTES = 2_000_000
MAX_ERROR_BODY_CHARS = 500


def extract_code(text, exclude=None):
    """Take the Python code out of a model reply. A block equal to `exclude` is ignored."""
    if text is None:
        return None
    if not isinstance(text, str):
        text = str(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    blocks = [block.strip() for block in blocks if block.strip()]
    if exclude and isinstance(exclude, str):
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
    url_value = cfg.get("url") if isinstance(cfg, dict) else None
    model_value = cfg.get("model") if isinstance(cfg, dict) else None
    if (not isinstance(url_value, str) or not url_value.strip()
            or not isinstance(model_value, str) or not model_value.strip()):
        raise RuntimeError("LLM config needs a url and a model")
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise RuntimeError("system prompt is empty or not text")
    if not isinstance(user_prompt, str) or not user_prompt.strip():
        raise RuntimeError("user prompt is empty or not text")
    url = url_value.strip()
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise RuntimeError("LLM config url must use http or https")
    temperature = cli_util.finite_number(temperature, None)
    if temperature is None:
        raise RuntimeError("temperature must be a finite number")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise RuntimeError("max_tokens must be a positive integer")
    url = url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {
        "model": model_value.strip(),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    try:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"could not encode the LLM request: {exc}") from exc
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if cfg.get("key"):
        headers["Authorization"] = f"Bearer {cfg['key']}"
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    data = None
    last_exc = None
    for attempt in range(3):
        retry_delay = None
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                raw_bytes = response.read(MAX_REPLY_BYTES + 1)
            if len(raw_bytes) > MAX_REPLY_BYTES:
                last_exc = f"reply is too large (over {MAX_REPLY_BYTES} bytes)"
                break
            raw = raw_bytes.decode("utf-8", errors="replace")
            try:
                data = json.loads(raw)
            except ValueError as exc:
                last_exc = f"reply is not valid JSON: {exc}"
                break
            break
        except urllib.error.HTTPError as exc:
            body_text = ""
            try:
                raw_body = exc.read(MAX_ERROR_BODY_CHARS + 1)
            except Exception as read_exc:
                raw_body = b""
                _ = read_exc
            if isinstance(raw_body, bytes):
                body_text = raw_body.decode("utf-8", errors="replace")
            elif isinstance(raw_body, str):
                body_text = raw_body
            body_text = " ".join(body_text.split())[:MAX_ERROR_BODY_CHARS]
            reason = "" if exc.reason is None else str(exc.reason)
            last_exc = f"HTTP {exc.code} {reason}".strip()
            if body_text:
                last_exc += f": {body_text}"
            if exc.code not in (408, 409, 425, 429, 500, 502, 503, 504):
                break
            retry_delay = cli_util.retry_after_seconds(exc)
        except NETWORK_ERRORS as exc:
            last_exc = exc
        if attempt < 2:
            delay = retry_delay if retry_delay is not None else 1.5 * (attempt + 1)
            if delay > 0:
                time.sleep(delay)
    if data is None:
        raise RuntimeError(f"LLM endpoint failed: {last_exc}")
    try:
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("reply content is not text")
        if not content.strip():
            raise ValueError("reply content is empty")
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"could not read the LLM reply: {exc}") from exc
    return content
