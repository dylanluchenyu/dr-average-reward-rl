"""定义两状态 hard MDP，并从真实转移核产生实验数据。

这里没有外部数据集。程序知道真实转移概率 P，然后模拟“向 generative model
查询下一状态”的过程，得到经验转移概率 P_hat。这里复用了保留的旧文件
``model/hard_mdp_unichain.py`` 中相同的转移和确定性 state reward（旧文件用
reward distribution 数组编码它）。两个 action 的真实分布相同，但必须独立
抽样；因此有限样本下两个 action 的 P_hat 通常不同。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HardInstance:
    """保存 hard instance 的固定参数。

    ``@dataclass`` 自动生成初始化函数；``frozen=True`` 表示实例创建后不能
    随意改参数。``n_states`` 和 ``n_actions`` 只是把固定形状写清楚，并非
    本实验中可自由配置的维度。
    """

    # p 是从一个状态切换到另一个状态的概率，正式实验比较 0.1/0.5/0.9。
    transition_probability: float = 0.1
    n_states: int = 2
    n_actions: int = 2

    def __post_init__(self) -> None:
        # __post_init__ 会在 dataclass 创建完成后自动调用，用来尽早拦截错误。
        # Chen 的 hard-instance 图使用 p=0.1/0.5/0.9，因此允许整个 (0,1)
        # 区间；p=0 或 1 会退化，所以排除两个端点。
        if not 0 < self.transition_probability < 1:
            raise ValueError("transition_probability must be in (0, 1)")
        if self.n_states != 2 or self.n_actions != 2:
            raise ValueError("this experiment intentionally uses two states/actions")

    @property
    def transition(self) -> np.ndarray:
        """返回真实转移核 ``P[state, action, next_state]``。

        例如 ``kernel[0, 1, 0]`` 表示：当前 state=0、选择 action=1 后，
        下一状态仍为 0 的概率。
        """

        p = self.transition_probability
        # shape=(2, 2, 2) 分别对应 state、action、next_state 三个下标。
        kernel = np.empty((2, 2, 2), dtype=float)
        # 在 state 0 留下的概率为 1-p，切换到 state 1 的概率为 p。
        # ``:`` 表示两个 action 都赋相同的一行概率，而不是只赋一个 action。
        kernel[0, :, :] = (1.0 - p, p)
        # 在 state 1 切换到 state 0 的概率为 p，留下的概率为 1-p。
        kernel[1, :, :] = (p, 1.0 - p)
        return kernel

    @property
    def state_reward(self) -> np.ndarray:
        """返回奖励：当前 state=0 得 1，state=1 得 0。

        论文允许 r(s,a,s')，这里使用不依赖 a 和 s' 的特殊情形，所以奖励
        是确定的，不需要像转移那样抽样。
        """

        return np.array([1.0, 0.0], dtype=float)

    def sample_empirical_kernel(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """每个 state-action pair 独立抽 n 次，返回 P_hat 和计数。

        返回值依次为：
        - ``counts / n``：把计数除以 n 得到经验概率 P_hat；
        - ``counts``：每种 next state 实际出现多少次。
        """

        # 抽样循环提取成通用函数；两状态时的 seed、循环顺序和结果完全不变。
        return sample_kernel(self.transition, n, seed)


def sample_kernel(population: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """沿用原抽样方式，允许任意 S×A×S；不加平滑或 pseudocount。"""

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


def derive_seed(base_seed: int, hard_p: float, n: int, replicate: int) -> int:
    """由 ``主 seed + p + n + 重复编号`` 生成唯一子 seed。

    这样无论并行任务先完成还是后完成，同一个 (n, replicate) 永远得到
    相同数据，因此 worker 数量不会改变 CSV。
    """

    # SeedSequence 接收整数；把 p 按 1e9 缩放后取整，避免直接依赖 float 的
    # 二进制表示。不同 p 的实验使用不同 seed，同时仍可完全复现。
    p_code = int(round(float(hard_p) * 1_000_000_000))
    sequence = np.random.SeedSequence([
        int(base_seed), p_code, int(n), int(replicate),
    ])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])
