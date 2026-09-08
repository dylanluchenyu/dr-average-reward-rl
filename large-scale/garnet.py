"""固定的 Garnet 风格环境：本项目按 Wang 等的文字描述独立实现。

来源：https://arxiv.org/html/2301.00858#S5（没有找到已确认、许可可复用的作者源码）。
原文没有给出精确生成程序；这里把 uniform 明确为概率单纯形上的均匀分布，
并将其 Gaussian state-action reward 扩展为本文的 transition-dependent R。
所有具体化选择见仓库 README；不是原作者实验的完整复现。
"""

from __future__ import annotations

import numpy as np


def make_garnet(states: int, actions: int, instance_seed: int) -> dict[str, np.ndarray]:
    """只生成一次 population P 和已知、固定的 R，不在 trial 中调用。"""

    if states < 2 or actions < 1:
        raise ValueError("need at least two states and one action")
    rng = np.random.default_rng(instance_seed)
    # Dirichlet(1,...,1) 在概率单纯形上均匀；不截断小概率，不混入人为保底质量。
    population = rng.dirichlet(np.ones(states), size=(states, actions))
    # sigma 在这里明确解释为标准差。每个 s,a 共用 sigma，但各 next state
    # 有不同的固定奖励；Gaussian 只在创建环境时抽取，不是每次交互重抽奖励。
    sigma = rng.uniform(0.0, 1.0, size=(states, actions))
    unscaled_reward = rng.normal(size=(states, actions, states)) * sigma[:, :, None]
    reward_min, reward_max = float(unscaled_reward.min()), float(unscaled_reward.max())
    reward = (unscaled_reward - reward_min) / (reward_max - reward_min)
    return {
        "P": population,
        "R": reward,
        "sigma": sigma,
        "reward_min": np.asarray(reward_min),
        "reward_max": np.asarray(reward_max),
        "instance_seed": np.asarray(instance_seed, dtype=np.uint64),
    }
