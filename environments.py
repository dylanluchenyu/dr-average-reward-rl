from dataclasses import dataclass

import numpy as np

from sampling import sample_kernel
from seeding import derive_stable_seed


@dataclass(frozen=True)
class HardInstance:

    stay_probability: float = .9
    n_states: int = 3
    n_actions: int = 2

    def __post_init__(self):
        if (type(self.stay_probability) not in (int, float)
                or not np.isfinite(self.stay_probability) or not 0 < self.stay_probability < 1):
            raise ValueError("stay_probability must be a finite number in (0,1)")
        if type(self.n_states) is not int or self.n_states != 3:
            raise ValueError("hard environment requires exactly three states")
        if type(self.n_actions) is not int or self.n_actions != 2:
            raise ValueError("hard environment requires exactly two actions: solid and dashed")

    @property
    def transition(self):
        p = self.stay_probability
        return np.asarray([
            [[p, 1-p, 0.], [p, 0., 1-p]],
            [[0., 1., 0.], [0., 0., 1.]],
            [[0., 0., 1.], [0., 1., 0.]],
        ])

    @property
    def reward(self):
        state_action_reward = np.asarray([[0., 0.], [1., 5/6], [1., 5/6]])
        return np.repeat(state_action_reward[:, :, None], self.n_states, axis=2)

    def sample_empirical_kernel(self, n, seed):
        return sample_kernel(self.transition, n, seed)


def make_garnet(states, actions, instance_seed):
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


def validate_garnet_structure(environment):
    states, actions = environment["states"], environment["actions"]
    if type(states) is not int or states < 3 or type(actions) is not int or actions < 2:
        raise ValueError("structured Garnet requires >=3 states and >=2 actions")
    transient = environment.get("transient_states")
    groups = environment.get("core_groups")
    if not isinstance(transient, list) or not transient:
        raise ValueError("transient_states must be a nonempty list")
    if (not isinstance(groups, list) or len(groups) < 2
            or any(not isinstance(group, list) or not group for group in groups)):
        raise ValueError("core_groups must contain at least two nonempty lists")
    partition = transient + [s for group in groups for s in group]
    if (any(type(s) is not int for s in partition) or len(partition) != states
            or set(partition) != set(range(states))):
        raise ValueError("transient_states and core_groups must partition all states exactly once")
    local = environment.get("local_actions")
    if type(local) is not int or not 0 < local < actions:
        raise ValueError("local_actions must leave at least one local and one global action")
    for field in ("transient_stay_probability", "uniform_mix"):
        value = environment.get(field)
        if type(value) not in (int, float) or not np.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"{field} must be finite and in (0,1)")


def make_weakly_communicating_garnet(environment, instance_seed):
    validate_garnet_structure(environment)
    states, actions = environment["states"], environment["actions"]
    transient, groups = environment["transient_states"], environment["core_groups"]
    core = [s for group in groups for s in group]
    stay, mix = environment["transient_stay_probability"], environment["uniform_mix"]
    local = environment["local_actions"]
    arrays = make_garnet(states, actions, instance_seed)
    rng = np.random.default_rng(derive_stable_seed(instance_seed, "weakly-communicating-garnet-v1"))
    population = np.zeros((states, actions, states))

    def distribution(size):
        return (1-mix)*rng.dirichlet(np.ones(size)) + mix/size

    for s in transient:
        for a in range(actions):
            population[s, a, transient] = stay*distribution(len(transient))
            population[s, a, core] = (1-stay)*distribution(len(core))
    for group in groups:
        for s in group:
            for a in range(actions):
                support = group if a < local else core
                population[s, a, support] = distribution(len(support))
    arrays["P"] = population
    return arrays


def case_definitions(environment):
    if environment["type"] == "hard":
        return [{"case_id": f"p={p:g}", "hard_p": float(p), "instance_seed": ""}
                for p in environment["p_values"]]
    if environment["type"] in {"garnet", "weakly_communicating_garnet"}:
        return [{"case_id": f"seed={seed}", "hard_p": "", "instance_seed": seed}
                for seed in environment["instance_seeds"]]
    raise ValueError("environment.type must be hard, garnet or weakly_communicating_garnet")


def build_cases(environment):
    cases = []
    for index, definition in enumerate(case_definitions(environment)):
        if environment["type"] == "hard":
            instance = HardInstance(stay_probability=definition["hard_p"],
                                    n_states=environment["states"], n_actions=environment["actions"])
            p = instance.transition
            arrays = {"P": p, "R": instance.reward}
        elif environment["type"] == "weakly_communicating_garnet":
            arrays = make_weakly_communicating_garnet(environment, definition["instance_seed"])
        else:
            arrays = make_garnet(environment["states"], environment["actions"], definition["instance_seed"])
        cases.append({**definition, "case_index": index, "environment": environment["type"], "arrays": arrays})
    return cases
