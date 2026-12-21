"""Shared CLI validation helpers for the ai-loop scripts."""

import math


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
