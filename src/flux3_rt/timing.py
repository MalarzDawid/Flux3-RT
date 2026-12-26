import time
from collections.abc import Callable

import torch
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

def warmup(fn: Callable[[], object], iterations: int = 10) -> None:
    for _ in range(iterations):
        fn()

    torch.cuda.synchronize()

def measure(
    fn: Callable[[], object],
    iterations: int = 100,
) -> list[float]:
    """Return synchronized wall-clock times in milliseconds."""

    times_ms = []

    for _ in range(iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        end = time.perf_counter()

        times_ms.append((end - start) * 1000)

    return times_ms