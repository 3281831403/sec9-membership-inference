"""Public smoke tests for membership inference defence."""

from __future__ import annotations

import pytest

from membership_inference import (
    check_confidence,
    check_label,
    coarsen,
    decide,
    evaluate,
    parse_response,
    response_state,
)

RESP = "label=spam; confidence=0.72; margin=15"
MASKED = "label=spam; confidence=0.85; margin=5"
SUPPRESSED = "label=spam; confidence=0.97; margin=30"


def held(stage, reason, bucket=None, state=None):
    return {
        "verdict": "none",
        "stage": stage,
        "reason": reason,
        "bucket": bucket,
        "state": state,
    }


def test_response_record_is_strict() -> None:
    parsed = parse_response("label=Spam; confidence=0.72; margin=15")
    assert parsed["label"] == "spam"
    assert parsed["confidence"] == "0.72"
    assert parsed["margin"] == "15"
    with pytest.raises(ValueError):
        parse_response(RESP + "; margin=20")
    with pytest.raises(ValueError):
        parse_response(RESP + "; note=1")
    with pytest.raises(ValueError):
        parse_response("label=spam; confidence=0.72")
    with pytest.raises(ValueError):
        check_label("9lives")


def test_confidence_is_percent_with_two_decimals() -> None:
    assert check_confidence("0") == 0
    assert check_confidence("1") == 100
    assert check_confidence("1.00") == 100
    assert check_confidence("0.87") == 87
    assert check_confidence("0.5") == 50
    assert check_confidence("0.05") == 5
    for bad in ("0.123", "0.050", "0.001", "1.01", "1.5", "2", "-0.5", "0.", "", "0.5 "):
        with pytest.raises(ValueError):
            check_confidence(bad)


def test_coarsening_rounds_down() -> None:
    assert coarsen(0, 10) == 0
    assert coarsen(87, 5) == 85
    assert coarsen(87, 10) == 80
    assert coarsen(99, 5) == 95
    assert coarsen(100, 10) == 100
    with pytest.raises(ValueError):
        coarsen(101, 5)
    with pytest.raises(ValueError):
        coarsen(50, 3)


def test_policy_needs_both_conditions() -> None:
    assert decide(96, 20) == "suppress"
    assert decide(96, 10) == "mask"
    assert decide(70, 30) == "allow"
    assert decide(95, 19) == "mask"
    assert decide(80, 0) == "mask"
    assert decide(79, 50) == "allow"


def test_state_and_pipeline() -> None:
    assert response_state("ready", "publish") == "served"
    assert response_state("served", "withdraw") == "withdrawn"
    for event in ("publish", "withdraw"):
        with pytest.raises(ValueError):
            response_state("withdrawn", event)
    with pytest.raises(ValueError):
        response_state("ready", "withdraw")
    assert evaluate(RESP, {"state": "ready", "event": "publish"}) == {
        "verdict": "allow",
        "stage": "settle",
        "reason": "",
        "bucket": 70,
        "state": "served",
    }
    assert evaluate(MASKED, {"state": "ready", "event": "publish"}) == {
        "verdict": "mask",
        "stage": "settle",
        "reason": "",
        "bucket": 80,
        "state": "served",
    }
    assert evaluate(SUPPRESSED, {"state": "ready", "event": "publish"}) == held(
        "policy", "suppressed", state="ready")
    assert evaluate(MASKED, {"state": "ready", "event": "withdraw"}) == held(
        "state", "bad_transition", state="ready")