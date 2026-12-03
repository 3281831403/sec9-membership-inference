"""Membership inference defence: confidence coarsening and response withholding.

A response carries a label, a confidence and a margin.  Confidence is converted
to integer percent, coarsened to a coarse bucket before release, and combined
with the margin to decide whether the response is released, masked or withheld.
"""

from __future__ import annotations

LABEL_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789_")
STATES = ("ready", "served", "withdrawn")
EVENTS = ("publish", "withdraw")
TERMINAL_STATES = ("withdrawn",)
_TRANSITIONS = {
    ("ready", "publish"): "served",
    ("served", "withdraw"): "withdrawn",
}
_ERROR = "invalid membership inference input"


def _digits(value, low, high):
    if not isinstance(value, str):
        raise ValueError(_ERROR)
    if not value.isascii() or not value.isdigit():
        raise ValueError(_ERROR)
    if len(value) > 1 and value[0] == "0":
        raise ValueError(_ERROR)
    if len(value) > 4:
        raise ValueError(_ERROR)
    number = int(value)
    if not low <= number <= high:
        raise ValueError(_ERROR)
    return number


def parse_response(text):
    """Parse the response; the label is normalised, numbers stay textual."""
    if not isinstance(text, str):
        raise ValueError(_ERROR)
    fields = {}
    for part in (item.strip() for item in text.split(";")):
        if not part:
            continue
        key, separator, value = part.partition("=")
        key = key.strip().lower()
        value = value.strip()
        if not separator or not key or not value:
            raise ValueError(_ERROR)
        if key not in ("label", "confidence", "margin"):
            raise ValueError(_ERROR)
        if key in fields:
            raise ValueError(_ERROR)
        fields[key] = value
    for name in ("label", "confidence", "margin"):
        if name not in fields:
            raise ValueError(_ERROR)
    return {
        "label": fields["label"].lower(),
        "confidence": fields["confidence"],
        "margin": fields["margin"],
    }


def check_label(value):
    """Return the canonical lowercase label."""
    if not isinstance(value, str):
        raise ValueError(_ERROR)
    text = value.strip().lower()
    if not 1 <= len(text) <= 16:
        raise ValueError(_ERROR)
    if not set(text) <= LABEL_CHARS:
        raise ValueError(_ERROR)
    if text[0].isdigit():
        raise ValueError(_ERROR)
    return text


def check_confidence(value):
    """Return confidence as integer percent with at most two decimals."""
    if not isinstance(value, str):
        raise ValueError(_ERROR)
    whole, separator, fraction = value.partition(".")
    if not whole.isascii() or not whole.isdigit() or not whole:
        raise ValueError(_ERROR)
    if separator:
        if not fraction or not fraction.isascii() or not fraction.isdigit():
            raise ValueError(_ERROR)
        if len(fraction) > 2:
            raise ValueError(_ERROR)
    if len(whole) > 2:
        raise ValueError(_ERROR)
    number = int(whole) * 100
    if separator:
        number += int(fraction.ljust(2, "0"))
    if not 0 <= number <= 100:
        raise ValueError(_ERROR)
    return number


def coarsen(percent, step):
    """Round confidence down to a coarse bucket."""
    if isinstance(percent, bool) or not isinstance(percent, int):
        raise ValueError(_ERROR)
    if not 0 <= percent <= 100:
        raise ValueError(_ERROR)
    if step not in (1, 5, 10):
        raise ValueError(_ERROR)
    return (percent // step) * step


def decide(percent, margin):
    """Combine confidence and margin into release, mask or suppress."""
    for value in (percent, margin):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(_ERROR)
        if not 0 <= value <= 100:
            raise ValueError(_ERROR)
    if percent >= 95 and margin >= 20:
        return "suppress"
    if percent >= 80:
        return "mask"
    return "allow"


def response_state(state, event):
    """Return the next response state; withdrawn is terminal."""
    if state not in STATES or event not in EVENTS:
        raise ValueError(_ERROR)
    if state in TERMINAL_STATES:
        raise ValueError(_ERROR)
    try:
        return _TRANSITIONS[(state, event)]
    except KeyError:
        raise ValueError(_ERROR) from None


def evaluate(text, ctx):
    """Walk parse, label, confidence, margin, policy, state and settle."""
    result = {
        "verdict": "none",
        "stage": "parse",
        "reason": "malformed",
        "bucket": None,
        "state": None,
    }
    if not isinstance(ctx, dict):
        return result
    try:
        frame = parse_response(text)
        state = ctx["state"]
        event = ctx["event"]
    except (ValueError, KeyError, TypeError):
        return result
    if state not in STATES or event not in EVENTS:
        return result
    result["state"] = state
    result["stage"] = "label"
    result["reason"] = "bad_label"
    try:
        check_label(frame["label"])
    except (ValueError, TypeError):
        return result
    result["stage"] = "confidence"
    result["reason"] = "bad_confidence"
    try:
        percent = check_confidence(frame["confidence"])
    except (ValueError, TypeError):
        return result
    result["stage"] = "margin"
    result["reason"] = "bad_margin"
    try:
        margin = _digits(frame["margin"], 0, 100)
    except (ValueError, TypeError):
        return result
    result["stage"] = "policy"
    result["reason"] = "suppressed"
    try:
        decision = decide(percent, margin)
    except (ValueError, TypeError):
        return result
    if decision == "suppress":
        return result
    bucket = coarsen(percent, 10 if decision == "mask" else 5)
    result["stage"] = "state"
    result["reason"] = "bad_transition"
    try:
        settled = response_state(state, event)
    except ValueError:
        return result
    result["bucket"] = bucket
    result["state"] = settled
    result["verdict"] = decision
    result["stage"] = "settle"
    result["reason"] = ""
    return result