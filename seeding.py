from __future__ import annotations

import hashlib

UNCERTAINTY_FAMILIES = ("kl", "fk", "tv", "wasserstein")


def derive_stable_seed(base_seed: int, *parts: object) -> int:

    payload = "|".join(map(str, (base_seed, *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def sampling_seed(base_seed, case, n, replicate):
    if case["environment"] == "hard":
        return derive_stable_seed(base_seed, "hard-instance", case["case_id"], n, replicate)
    return derive_stable_seed(base_seed, "large-scale", case["instance_seed"], n, replicate)
