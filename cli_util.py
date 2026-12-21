"""Shared CLI validation helpers for the ai-loop scripts."""


def _flag(name):
    return "--" + name.replace("_", "-")


def require_positive(args, names):
    """Reject arguments that are not greater than 0."""
    for name in names:
        value = getattr(args, name)
        if value <= 0:
            raise SystemExit(f"{_flag(name)} must be greater than 0, got {value}.")


def require_range(args, name, low, high):
    """Reject an argument outside the inclusive range [low, high]."""
    value = getattr(args, name)
    if not low <= value <= high:
        raise SystemExit(f"{_flag(name)} must be between {low} and {high}, got {value}.")
