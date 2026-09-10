"""环境工厂：把手工 hard MDP 或随机 Garnet 都表示成 P[S,A,S]、R[S,A,S]。"""

from dataclasses import dataclass

import numpy as np

from sampling import sample_kernel


@dataclass(frozen=True)
class HardInstance:
    """两状态的对称转移；正式配置为两个 action，所有 nominal action rows 相同。"""

    transition_probability: float = 0.1
    n_states: int = 2
    n_actions: int = 2

    def __post_init__(self):
        if not 0 < self.transition_probability < 1:
            raise ValueError("transition_probability must be in (0, 1)")
        if self.n_states != 2:
            raise ValueError("hard environment requires exactly two states")
        if not isinstance(self.n_actions, int) or self.n_actions < 1:
            raise ValueError("actions must be a positive integer")

    @property
    def transition(self):
        p = self.transition_probability
        kernel = np.empty((2, self.n_actions, 2), dtype=float)
        kernel[0, :, :] = (1 - p, p)
        kernel[1, :, :] = (p, 1 - p)
        return kernel

    @property
    def reward(self):
        reward = np.empty((2, self.n_actions, 2), dtype=float)
        reward[0, :, :] = 1.
        reward[1, :, :] = 0.
        return reward

    def sample_empirical_kernel(self, n, seed):
        return sample_kernel(self.transition, n, seed)


def make_garnet(states, actions, instance_seed):
    """固定 seed 生成 Dirichlet 转移和一次性 Gaussian 奖励，再将整张 R 缩放到 [0,1]。"""
    if states < 2 or actions < 1:
        raise ValueError("need at least two states and one action")
    rng = np.random.default_rng(instance_seed)
    population = rng.dirichlet(np.ones(states), size=(states, actions))
    sigma = rng.uniform(0., 1., size=(states, actions))
    unscaled_reward = rng.normal(size=(states, actions, states)) * sigma[:, :, None]
    reward_min, reward_max = float(unscaled_reward.min()), float(unscaled_reward.max())
    if reward_max <= reward_min:
        raise ValueError("Garnet reward range must be positive")
    return {
        "P": population, "R": (unscaled_reward - reward_min) / (reward_max - reward_min),
        "sigma": sigma, "reward_min": np.asarray(reward_min), "reward_max": np.asarray(reward_max),
        "instance_seed": np.asarray(instance_seed, dtype=np.uint64),
    }


def case_definitions(environment):
    """一个 case 是一份固定 nominal MDP；p 扫描和环境 seed 扫描都用这层表示。"""
    if environment["type"] == "hard":
        return [{"case_id": f"p={p:g}", "hard_p": float(p), "instance_seed": ""}
                for p in environment["p_values"]]
    if environment["type"] == "garnet":
        return [{"case_id": f"seed={seed}", "hard_p": "", "instance_seed": seed}
                for seed in environment["instance_seeds"]]
    raise ValueError("environment.type must be hard or garnet")


def build_cases(environment):
    """统一返回 case 描述和完整 P、R；求解器不再区分环境类型。"""
    cases = []
    for index, definition in enumerate(case_definitions(environment)):
        if environment["type"] == "hard":
            instance = HardInstance(definition["hard_p"], environment["states"], environment["actions"])
            p = instance.transition
            arrays = {"P": p, "R": instance.reward}
        else:
            arrays = make_garnet(environment["states"], environment["actions"], definition["instance_seed"])
        cases.append({**definition, "case_index": index, "environment": environment["type"], "arrays": arrays})
    return cases
