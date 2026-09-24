"""Historical two-state fixture, retained only for independent solver regression checks."""

from dataclasses import dataclass

import numpy as np

from sampling import sample_kernel


@dataclass(frozen=True)
class TwoStateInstance:
    transition_probability: float = .1
    n_states: int = 2
    n_actions: int = 2

    def __post_init__(self):
        if not 0 < self.transition_probability < 1:
            raise ValueError("transition_probability must be in (0, 1)")
        if self.n_states != 2 or type(self.n_actions) is not int or self.n_actions < 1:
            raise ValueError("two-state fixture requires two states and positive actions")

    @property
    def transition(self):
        p = self.transition_probability
        kernel = np.empty((2, self.n_actions, 2), dtype=float)
        kernel[0, :, :] = (1-p, p)
        kernel[1, :, :] = (p, 1-p)
        return kernel

    @property
    def reward(self):
        reward = np.empty((2, self.n_actions, 2), dtype=float)
        reward[0, :, :] = 1.
        reward[1, :, :] = 0.
        return reward

    def sample_empirical_kernel(self, n, seed):
        return sample_kernel(self.transition, n, seed)


def derive_seed(base_seed, hard_p, n, replicate):
    """Historical sample stream; not used by the three-state experiment."""
    p_code = int(round(float(hard_p) * 1_000_000_000))
    sequence = np.random.SeedSequence([int(base_seed), p_code, int(n), int(replicate)])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])
