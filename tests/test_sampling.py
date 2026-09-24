"""检查 synthetic transition data 的抽样是否可复现、样本量是否正确。"""

from __future__ import annotations

import numpy as np

from validation.two_state_fixture import TwoStateInstance as HardInstance, derive_seed
from sampling import sample_kernel


def test_general_sampling_keeps_original_random_sequence():
    """提取公用函数之后，旧 hard instance 的每次抽样逐元素保持不变。"""
    p = HardInstance(0.1).transition
    rng = np.random.default_rng(123)
    expected = np.asarray([[rng.multinomial(100, p[s, a]) for a in range(2)] for s in range(2)])
    empirical, counts = sample_kernel(p, 100, 123)
    np.testing.assert_array_equal(counts, expected)
    np.testing.assert_array_equal(empirical, expected / 100)


def test_general_sampling_counts_support_and_reproducibility():
    """每一行恰好 n 次；零概率状态不出现；相同 seed 可重现。"""
    p = np.zeros((5, 3, 5))
    p[..., :2] = [0.3, 0.7]
    empirical, counts = sample_kernel(p, 316, 20260828)
    np.testing.assert_array_equal(counts.sum(-1), np.full((5, 3), 316))
    np.testing.assert_array_equal(empirical, counts / 316)
    np.testing.assert_array_equal(counts[..., 2:], 0)
    np.testing.assert_array_equal(counts, sample_kernel(p, 316, 20260828)[1])


def test_sampling_is_deterministic_for_same_seed() -> None:
    """同一 seed 重跑必须得到完全相同的计数和经验转移核。"""

    instance = HardInstance(0.1)
    seed = derive_seed(20260828, 0.1, 1000, 7)
    p1, c1 = instance.sample_empirical_kernel(1000, seed)
    p2, c2 = instance.sample_empirical_kernel(1000, seed)
    assert np.array_equal(c1, c2)
    assert np.array_equal(p1, p2)


def test_each_state_action_pair_uses_exactly_n_samples() -> None:
    """四个 state-action pair 都应各抽 n 次，而不是四者合计 n 次。

    这里不靠“两个随机计数碰巧不相等”来声称独立，因为相等也可能由随机性
    正常产生。独立抽样由 ``sample_empirical_kernel`` 中四次 multinomial 调用
    保证；本测试只核查可观测且必然成立的样本量与归一化关系。
    """

    instance = HardInstance(0.1)
    n = 137
    empirical, counts = instance.sample_empirical_kernel(
        n, derive_seed(20260828, 0.1, n, 3)
    )

    # axis=2 是 next_state 维度；求和后得到每个 (state, action) 的抽样总数。
    assert counts.shape == (2, 2, 2)
    assert np.all(counts.sum(axis=2) == n)
    assert np.array_equal(empirical, counts / float(n))
    assert np.allclose(empirical.sum(axis=2), 1.0)


def test_historical_two_state_parameters_are_supported() -> None:
    """历史两状态回归 fixture 的三组 p 仍构成合法转移核。"""

    for hard_p in (0.1, 0.5, 0.9):
        kernel = HardInstance(hard_p).transition
        assert np.allclose(kernel.sum(axis=2), 1.0)
