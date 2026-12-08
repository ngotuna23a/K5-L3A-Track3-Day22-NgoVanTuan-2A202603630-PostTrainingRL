"""S4: fixed-length normalization (Dr. GRPO-style scalar aggregation)."""

from rlvr.objectives import aggregate_loss


def fixed_length_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Divide the masked token-loss sum by batch_size * max_len.

    This illustrates only aggregation, not a full Dr. GRPO trainer. In particular,
    this function does not change advantage normalization or the training profile.
    max_len must bound every row. Padding and truncated rows retain zero weight
    in the numerator while the denominator stays fixed.
    """
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len must be a positive integer")
    aggregate_loss(per_token, mask, "dapo")  # Validate the same token and mask contract.
    if any(len(row) > max_len for row in per_token):
        raise ValueError("Token row exceeds max_len")
    if not per_token:
        return 0.0
    total = sum(value for row, flags in zip(per_token, mask) for value, flag in zip(row, flags) if flag)
    return total / (len(per_token) * max_len)
