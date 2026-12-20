"""Reasoning runs cut off by their token limit: one default and one check for every runner that generates reasoning before an answer."""
P3_TOKENS = 2048            # max new tokens of the reasoning (a limit of 256 cut D3c and D6 off before the answer)
TRUNCATION_LIMIT = 0.05     # a reasoning run with more than this share of cut-off rows fails


def truncation_failure(truncated, label, limit=TRUNCATION_LIMIT):
    """A message when more than ``limit`` of the per-row ``truncated`` flags are true, else None. An empty list is not a failure."""
    flags = [bool(t) for t in truncated]
    if not flags:
        return None
    rate = sum(flags) / len(flags)
    if rate > limit:
        return "TRUNCATED: %s: %d of %d reasoning rows (%.1f%%) hit the token limit before the answer (allowed: %.0f%%); raise the limit and rerun" % (
            label, sum(flags), len(flags), 100.0 * rate, 100.0 * limit)
    return None
