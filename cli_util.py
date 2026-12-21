"""Shared CLI validation and strict JSON/UTF-8 helpers for the ai-loop scripts."""

import email.utils
import json
import math
from datetime import datetime, timezone

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
PNG_END = b"\x00\x00\x00\x00IEND\xaeB`\x82"


def _flag(name):
    return "--" + name.replace("_", "-")


def _finite_number(value):
    """Return a finite float for numeric CLI values, or None for bad values."""
    if isinstance(value, bool) or value is None:
        return None
    if not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def finite_number(value, default=0.0):
    """Return a finite float, or `default` for missing/non-finite values."""
    number = _finite_number(value)
    return default if number is None else number


def png_problem(raw):
    """Return None for a complete PNG, else a short reason (empty, not a PNG, damaged)."""
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        return "empty"
    data = bytes(raw)
    if not data.startswith(PNG_MAGIC):
        return "not a PNG"
    if b"IHDR" not in data[8:33] or not data.endswith(PNG_END):
        return "damaged or truncated"
    return None


def retry_after_seconds(exc, default=None, max_seconds=60.0):
    """Read an HTTP Retry-After header (seconds or HTTP date) from an HTTP error."""
    headers = getattr(exc, "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return default
    try:
        value = headers.get("Retry-After")
    except (AttributeError, TypeError):
        return default
    if value is None:
        return default
    text = str(value).strip()
    seconds = None
    try:
        seconds = float(text)
    except (TypeError, ValueError):
        try:
            when = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return default
        if when is None:
            return default
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(seconds):
        return default
    seconds = max(0.0, seconds)
    if max_seconds is not None:
        seconds = min(seconds, max_seconds)
    return seconds


def require_positive(args, names):
    """Reject arguments that are not finite numbers greater than 0."""
    for name in names:
        value = getattr(args, name, None)
        number = _finite_number(value)
        if number is None or number <= 0:
            raise SystemExit(f"{_flag(name)} must be greater than 0, got {value}.")


def require_range(args, name, low, high):
    """Reject an argument outside the inclusive range [low, high]."""
    value = getattr(args, name, None)
    number = _finite_number(value)
    if number is None or not low <= number <= high:
        raise SystemExit(f"{_flag(name)} must be between {low} and {high}, got {value}.")


def _as_text(value):
    """Turn subprocess output into text without raising on bad bytes."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    return ""


as_text = _as_text


def _reject_constant(token):
    raise ValueError(f"non-finite JSON number: {token}")


reject_constant = _reject_constant


def _has_nonfinite(value):
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_has_nonfinite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_nonfinite(item) for item in value)
    return False


has_nonfinite = _has_nonfinite


def _json_safe(value):
    """Copy JSON data with non-finite floats replaced by null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


json_safe = _json_safe


def print_json(payload):
    """Print one clean, strict JSON document (indent 2, no NaN/Infinity)."""
    print(json.dumps(_json_safe(payload), indent=2, allow_nan=False))


def decode_json(text, *, require_object=False):
    """Parse strict JSON text; reject NaN/Infinity and optionally non-objects.

    Raises ValueError with a short message on syntax, non-finite or type errors.
    """
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"not valid JSON: {exc}") from exc
    except TypeError as exc:
        raise ValueError(f"not valid JSON: {exc}") from exc
    if _has_nonfinite(data):
        raise ValueError("contains non-finite JSON numbers")
    if require_object and not isinstance(data, dict):
        raise ValueError("must be a JSON object")
    return data


def read_utf8_text(path):
    """Read a file as strict UTF-8 text. Raises OSError or UnicodeDecodeError."""
    with open(path, "rb") as handle:
        raw = handle.read()
    return raw.decode("utf-8")


def write_utf8_text(path, text):
    """Write UTF-8 text. Raises OSError, TypeError or UnicodeError."""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def read_utf8_json(path, *, require_object=False):
    """Read a strict UTF-8 JSON file. Raises OSError or ValueError."""
    try:
        raw = read_utf8_text(path)
    except UnicodeDecodeError as exc:
        raise ValueError(f"not valid UTF-8: {exc}") from exc
    return decode_json(raw, require_object=require_object)


def write_utf8_json(path, data, *, indent=2, sanitize=False, trailing_newline=False):
    """Write strict JSON as UTF-8. Non-finite values are rejected unless sanitize=True."""
    payload = _json_safe(data) if sanitize else data
    text = json.dumps(payload, indent=indent, allow_nan=False)
    if trailing_newline:
        text += "\n"
    write_utf8_text(path, text)
    return None
