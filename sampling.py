"""从任意有限 state-action 转移核抽取经验转移核。"""

from __future__ import annotations

import numpy as np


def sample_kernel(population: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """每个 ``(state, action)`` 独立抽 ``n`` 次，返回 ``P_hat`` 与 counts。

    此函数不加 smoothing 或 pseudocount；hard-instance 与 large-scale 因而
    对同一种“每行独立 multinomial 抽样”采用完全相同的定义。
    """

    if n < 2 or int(n) != n:
        raise ValueError("n must be an integer at least 2")
    population = np.asarray(population, dtype=float)
    if (population.ndim != 3 or population.shape[0] != population.shape[2]
            or not np.isfinite(population).all() or np.any(population < 0)
            or not np.allclose(population.sum(axis=-1), 1, rtol=0, atol=1e-12)):
        raise ValueError("population must be a probability kernel of shape (S,A,S)")
    rng = np.random.default_rng(seed)
    counts = np.empty_like(population, dtype=np.int64)
    for state in range(population.shape[0]):
        for action in range(population.shape[1]):
            counts[state, action] = rng.multinomial(int(n), population[state, action])
    return counts / float(n), counts
