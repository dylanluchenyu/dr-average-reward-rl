"""跨实验可复现的随机种子派生。"""

from __future__ import annotations

import hashlib

import numpy as np


UNCERTAINTY_FAMILIES = ("kl", "fk", "tv", "wasserstein")


def derive_stable_seed(base_seed: int, *parts: object) -> int:
    """从主 seed 与任务标识生成跨进程稳定的派生 seed。"""

    payload = "|".join(map(str, (base_seed, *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def derive_seed(base_seed: int, hard_p: float, n: int, replicate: int) -> int:
    """保留原 hard-instance 的 SeedSequence，合并目录不改变已有实验样本。"""
    p_code = int(round(float(hard_p) * 1_000_000_000))
    sequence = np.random.SeedSequence([int(base_seed), p_code, int(n), int(replicate)])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def sampling_seed(base_seed, case, n, replicate):
    """从某个 uncertainty family 的 base seed 派生 trial seed；不依赖 worker 数。"""
    if case["environment"] == "hard":
        return derive_seed(base_seed, case["hard_p"], n, replicate)
    return derive_stable_seed(base_seed, "large-scale", case["instance_seed"], n, replicate)
