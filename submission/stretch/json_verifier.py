"""S3: strict JSON verifier for an integer net_quantity field."""

import json

from rlvr.verifiers import verify_integer


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Non-JSON numeric constant: {value}")


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """Accept exactly {"net_quantity": integer}, with no extra or duplicate keys.

    Reject booleans, floats, strings, non-finite constants and truncated output.
    The reference answer uses the canonical C0 integer contract.
    """
    if (not isinstance(text, str) or type(truncated) is not bool or truncated
            or verify_integer(answer, answer) != 1.0):
        return 0.0
    try:
        payload = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, TypeError, RecursionError):
        return 0.0
    if (not isinstance(payload, dict) or set(payload) != {"net_quantity"}
            or type(payload["net_quantity"]) is not int):
        return 0.0
    return float(str(payload["net_quantity"]) == answer)
