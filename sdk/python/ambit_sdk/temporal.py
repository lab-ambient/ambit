"""Reference causal-window filtering before encoding/fusion."""
import numpy as np


def causal_mask(valid, start, end, available, *, query_start, query_end, decision_time):
    valid = np.asarray(valid)
    start, end, available = map(np.asarray, (start, end, available))
    if valid.dtype != np.bool_ or any(x.shape != valid.shape for x in (start, end, available)):
        raise ValueError('time arrays and boolean mask must have identical shapes')
    if any(x.dtype.kind not in 'iu' for x in (start, end, available)):
        raise ValueError('timestamps must be integer microseconds')
    limits = np.iinfo(np.int64)
    queries = (query_start, query_end, decision_time)
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or not limits.min <= x <= limits.max for x in queries):
        raise ValueError('query timestamps must be scalar int64 microseconds')
    if any(x.dtype.kind == 'u' and np.any(x > limits.max) for x in (start, end, available)):
        raise ValueError('timestamps exceed int64 range')
    if query_start > query_end or query_end > decision_time or np.any(valid & (start > end)):
        raise ValueError('invalid causal interval')
    return valid & (start >= query_start) & (end <= query_end) & (available <= decision_time)
