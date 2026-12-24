import numpy as np

def summarize(times_ms: list[float]) -> dict[str, float]:
    if len(times_ms) == 0:
        raise ValueError("times_ms is empty: no measurements were recorded")
    return {
        "p50": float(np.median(times_ms)),
        "p95": float(np.quantile(times_ms, q=0.95)),
        "mean": float(np.mean(times_ms)),
        "min": float(np.min(times_ms)),
        "max": float(np.max(times_ms)),
    }