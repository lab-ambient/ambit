"""Reference causal-window filtering before encoding/fusion."""
import numpy as np


def causal_mask(valid, start, end, available, *, query_start, query_end, decision_time):
    valid = np.asarray(valid)
    start, end, available = map(np.asarray, (start, end, available))
    if valid.dtype != np.bool_ or any(x.shape != valid.shape for x in (start, end, available)):
        raise ValueError('time arrays and boolean mask must have identical shapes')
    if any(x.dtype.kind not in 'iu' for x in (start, end, available)):
        raise ValueError('timestamps must be integer microseconds')
    if query_start > query_end or query_end > decision_time or np.any(valid & (start > end)):
        raise ValueError('invalid causal interval')
    return valid & (start >= query_start) & (end <= query_end) & (available <= decision_time)
