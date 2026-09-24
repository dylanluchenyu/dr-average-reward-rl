"""环境工厂：把手工 hard MDP 或随机 Garnet 都表示成 P[S,A,S]、R[S,A,S]。"""

from dataclasses import dataclass

import numpy as np

from sampling import sample_kernel


@dataclass(frozen=True)
class HardInstance:
    """Figure 2(b) 的固定 nominal MDP；action 0/1 分别是 solid/dashed。

    状态 0 在所有策略下 transient；{1,2} 是 closed communicating core。
    原始奖励保留为 -5、1、0，不做归一化。
    Source: https://arxiv.org/html/2408.16262v1#S3.F2
    """

    n_states: int = 3
    n_actions: int = 2

    def __post_init__(self):
        if type(self.n_states) is not int or self.n_states != 3:
            raise ValueError("hard environment requires exactly three states")
        if type(self.n_actions) is not int or self.n_actions != 2:
            raise ValueError("hard environment requires exactly two actions: solid and dashed")

    @property
    def transition(self):
        return np.asarray([
            [[.9, .1, 0.], [.9, 0., .1]],
            [[0., 1., 0.], [0., 0., 1.]],
            [[0., 0., 1.], [0., 1., 0.]],
        ])

    @property
    def reward(self):
        state_action_reward = np.asarray([[-5., -5.], [1., 0.], [1., 0.]])
        # r(s,a) 与 next state 无关；显式扩展为通用算子要求的 (S,A,S)。
        return np.repeat(state_action_reward[:, :, None], self.n_states, axis=2)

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
    """hard 是一份固定 nominal MDP；Garnet 每个环境 seed 对应一份 MDP。"""
    if environment["type"] == "hard":
        return [{"case_id": "weakly-communicating", "hard_p": "", "instance_seed": ""}]
    if environment["type"] == "garnet":
        return [{"case_id": f"seed={seed}", "hard_p": "", "instance_seed": seed}
                for seed in environment["instance_seeds"]]
    raise ValueError("environment.type must be hard or garnet")


def build_cases(environment):
    """统一返回 case 描述和完整 P、R；求解器不再区分环境类型。"""
    cases = []
    for index, definition in enumerate(case_definitions(environment)):
        if environment["type"] == "hard":
            instance = HardInstance(n_states=environment["states"], n_actions=environment["actions"])
            p = instance.transition
            arrays = {"P": p, "R": instance.reward}
        else:
            arrays = make_garnet(environment["states"], environment["actions"], definition["instance_seed"])
        cases.append({**definition, "case_index": index, "environment": environment["type"], "arrays": arrays})
    return cases
