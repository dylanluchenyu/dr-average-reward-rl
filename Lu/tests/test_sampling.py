"""检查 synthetic transition data 的抽样是否可复现、样本量是否正确。"""

from __future__ import annotations

import numpy as np

from hard_instance import HardInstance, derive_seed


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


def test_three_hard_instance_parameters_are_supported() -> None:
    """正式图中的三组 p 都应构造出合法随机转移核。"""

    for hard_p in (0.1, 0.5, 0.9):
        kernel = HardInstance(hard_p).transition
        assert np.allclose(kernel.sum(axis=2), 1.0)
