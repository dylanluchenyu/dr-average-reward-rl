# robust_bellman.py Walkthrough

This document follows [robust_bellman.py](../robust_bellman.py) in code order.
It explains what each function/class does, what its main variables mean, and
what it returns. The formulas use plain text for stable GitHub rendering.

## Overall Flow

The module evaluates and solves the optimal robust Bellman equations used in
the experiments.

```text
P[s,a,x] = transition center from state s, action a, to next state x
R[s,a,x] = transition reward
V[x]     = continuation value
z[s,a,x] = R[s,a,x] + gamma * V[x]
```

There are two rectangularity settings:

```text
SA-rec: each (s,a) has its own ambiguity budget
S-rec:  all actions at the same state share one ambiguity budget
```

There are four uncertainty families:

```text
kl, fk, tv, wasserstein
```

In this code, `fk` means only `f2`, and Wasserstein is reduced to TV under the
implemented discrete ground metric.

## ModelSpec

```python
@dataclass(frozen=True)
class ModelSpec:
```

This is the model descriptor passed into every Bellman function.

Fields:

```text
name                experiment name such as sa_kl or s_tv
rectangularity      SA or S
uncertainty         kl, fk, tv, or wasserstein
radius              ambiguity radius
f_k                 f-divergence exponent, currently must be 2
wasserstein_order   Wasserstein order
ground_distance     distance between distinct states in the discrete metric
```

It stores configuration only. It does not compute a Bellman value.

### __post_init__

```python
def __post_init__(self):
```

Runs validation after a `ModelSpec` is created.

It rejects:

```text
rectangularity not in {SA, S}
uncertainty not in {kl, fk, tv, wasserstein}
negative or non-finite radius
f_k not equal to 2
invalid Wasserstein order
invalid ground_distance
```

Return: nothing. Invalid input raises `ValueError`.

### radius_cost

```python
@property
def radius_cost(self):
```

Returns the powered radius for Wasserstein and the ordinary radius otherwise:

```text
wasserstein: radius ** wasserstein_order
others:      radius
```

Return: one float.

Note: the current Bellman operator handles Wasserstein by first converting it
to TV using the discrete ground distance, so this property is mostly a
configuration helper.

## make_spec

```python
def make_spec(model_name, radius, **parameters):
```

Creates a `ModelSpec` from a string model name.

Examples:

```python
make_spec("sa_kl", 0.01)
make_spec("s_wasserstein", 0.1, order=2, ground_distance=1)
```

What it does:

```text
sa_* -> rectangularity = SA
s_*  -> rectangularity = S
*_kl -> uncertainty = kl
*_fk -> uncertainty = fk
*_tv -> uncertainty = tv
*_wasserstein -> uncertainty = wasserstein
```

Optional parameters:

```text
k                default 2
order            default 2
ground_distance  default 1
```

Return: one `ModelSpec`.

## _validate_mdp_inputs

```python
def _validate_mdp_inputs(kernel, reward):
```

Checks and normalizes the MDP arrays.

Inputs:

```text
kernel: shape (S,A,S), transition center P or P_hat
reward: shape (S,A,S), transition reward R
```

It requires:

```text
kernel is finite and nonnegative
each kernel[s,a,:] sums to one
reward has exactly the same shape as kernel
reward is finite
```

It returns:

```text
(P, r)
```

Both are float arrays with shape `(S,A,S)`. The row normalization only removes
tiny floating-point row-sum error; it does not add pseudocounts.

## _tv_row_bounds

```python
def _tv_row_bounds(p, z, radius):
```

Solves one batch of independent TV row problems:

```text
min_q q @ z
subject to TV(q,p) <= radius
```

Here `TV(q,p) = 0.5 * L1(q-p)`.

Inputs:

```text
p:      shape (M,S), M independent probability rows
z:      shape (M,S), matching payoff rows
radius: TV budget for each row
```

Code idea:

1. Sort each payoff row.
2. Put new mass on the lowest-payoff next state.
3. Remove mass from highest-payoff next states until the TV budget is used or
   the lowest-payoff state reaches probability one.

Return:

```text
(lower, upper)
```

Both have shape `(M,)` and bracket the worst-case expectation.

Used for:

```text
SA-TV
S-TV through _s_row_bounds
Wasserstein after reduction to TV
```

## _kl_row_bounds

```python
def _kl_row_bounds(p, z, radius, oracle_tol):
```

Solves one batch of independent KL row problems:

```text
min_q q @ z
subject to KL(q || p) <= radius
support(q) subset support(p)
```

Inputs:

```text
p:          shape (M,S)
z:          shape (M,S)
radius:     KL budget
oracle_tol: target gap between lower and upper numerical bounds
```

Special cases:

```text
radius = 0        -> return p @ z
large enough KL   -> return the minimum supported payoff
p[x] = 0          -> q[x] must stay 0
```

Active case:

```text
q_t(x) proportional to p(x) * exp(-t * normalized_z(x))
```

The code searches over `t`. During the search it keeps:

```text
lower = dual lower bound
upper = feasible primal upper bound
```

It stops when `max(upper-lower) <= oracle_tol`.

Return:

```text
(lower, upper)
```

Both have shape `(M,)`.

### evaluate

```python
def evaluate(t):
```

This nested helper is used only inside `_kl_row_bounds`.

Input:

```text
t: one tilt parameter per active row
```

It builds the tilted `q`, computes its KL cost, and returns:

```text
(cost, dual, primal)
```

Each output has one entry per active row.

## _projection

```python
def _projection(p, z, target, family):
```

This is the row helper used by the S-rectangular solver.

The independent row helpers answer:

```text
given a budget, how small can q @ z be?
```

`_projection` answers:

```text
given a target h, what is the least ambiguity cost needed so q @ z <= h?
```

Inputs:

```text
p:      shape (M,S), flattened action rows
z:      shape (M,S)
target: shape (M,)
family: kl, fk, or tv
```

Wasserstein has already been converted to TV before this function is called.

Return:

```text
(q, cost, beta, psi, cost_pad, psi_pad)
```

Meanings:

```text
q         row distribution trying to reach the target
cost      ambiguity distance from p to q
beta      multiplier for the payoff target constraint
psi       dual helper value used by _s_row_bounds
cost_pad  floating-point padding for cost
psi_pad   floating-point padding for psi
```

Important: `beta` here is a numerical dual multiplier. It is not a probability
parameter from the paper.

Branches:

```text
nominal mean already <= target -> keep q = p
target at minimum payoff       -> use endpoint distribution
family = tv                    -> least mass transfer
family = fk                    -> f2 active-set projection
family = kl                    -> exponential-tilt projection
```

Used only by `_s_row_bounds`.

## _fk_row_bounds

```python
def _fk_row_bounds(p, z, radius, oracle_tol):
```

Solves one batch of independent f2 row problems:

```text
min_q q @ z
subject to f2(q,p) <= radius
support(q) subset support(p)
```

where

```text
f2(q,p) = 0.5 * sum_x (q[x]-p[x])^2 / p[x]
```

Inputs:

```text
p:          shape (M,S)
z:          shape (M,S)
radius:     f2 budget
oracle_tol: accepted for a uniform helper interface
```

Special cases:

```text
radius = 0                  -> return p @ z
large enough radius         -> return minimum supported payoff
all supported payoffs equal -> return that constant payoff
```

Active case: the worst-case `q` has an active-set affine form. The code removes
states whose tentative probability becomes nonpositive, then recomputes until
the active set stabilizes.

Return:

```text
(lower, upper)
```

Both have shape `(M,)`.

## _s_row_bounds

```python
def _s_row_bounds(p, z, budget, family, oracle_tol):
```

Solves the S-rectangular one-step robust problem, one state at a time:

```text
max_phi min_q sum_a phi[a] * q_a @ z_a
subject to one shared state budget over all actions
```

The code uses the equivalent minimax form:

```text
min_q max_a q_a @ z_a
```

This does not mean the optimal controller must be deterministic. When several
actions are active, the dual multipliers from `_projection` define the
randomized action distribution:

```text
phi[a] = beta[a] / sum_b beta[b]
```

Inputs:

```text
p:          shape (N,A,S), all action rows for each state
z:          shape (N,A,S)
budget:     shared budget, usually A * radius
family:     kl, fk, or tv
oracle_tol: target bracket gap
```

Code idea:

1. Compute nominal action means.
2. Try a pure-action shortcut for easy states.
3. For remaining states, search for a common target payoff.
4. Use `_projection` to compute how much budget each action needs to reach
   that target.
5. If total cost is feasible, update the upper bound.
6. Use `beta` and `psi` from `_projection` to update the lower bound.
7. Stop when the statewise bracket gap is small enough.

Return:

```text
(lower, upper)
```

Both have shape `(N,)`, one robust Bellman value bracket per state.

## robust_bellman_operator

```python
def robust_bellman_operator(value, kernel, reward, gamma, spec, dual_tol=1e-10):
```

This is the public one-step robust Bellman operator.

It answers:

```text
return T_gamma(value)
```

Inputs:

```text
value:    shape (S,)
kernel:   shape (S,A,S), P or P_hat
reward:   shape (S,A,S)
gamma:    in [0,1]
spec:     ModelSpec
dual_tol: inner numerical tolerance
```

Code path:

1. Validate `kernel`, `reward`, `value`, and `gamma`.
2. Center the input value for numerical conditioning:

   ```text
   offset = gamma * value[0]
   z = reward + gamma * (value - value[0])
   ```

3. Convert Wasserstein to TV under the discrete metric.
4. Dispatch:

   ```text
   S-rec      -> _s_row_bounds(P, z, A * budget, family, dual_tol)
   SA-rec KL  -> _kl_row_bounds(flat_rows, flat_z, budget, dual_tol)
   SA-rec f2  -> _fk_row_bounds(flat_rows, flat_z, budget, dual_tol)
   SA-rec TV  -> _tv_row_bounds(flat_rows, flat_z, budget)
   ```

5. Add back `offset`.
6. For SA-rec, reshape row values to `(S,A)` and maximize over actions.
7. Return the midpoint of the numerical lower/upper bracket.

Return:

```text
array with shape (S,)
```

It returns only the Bellman value vector. It does not return a policy, a gain,
a bias, or the adversarial kernel.

## RobustDiscountedValueSolution

```python
@dataclass(frozen=True)
class RobustDiscountedValueSolution:
```

Return container for `solve_robust_discounted_value`.

Fields:

```text
value         complete discounted value vector
scaled_value  (1-gamma) * value, used by the experiments
residual      numerical residual of V = T_gamma(V)
iterations    number of outer iterations
converged     whether the requested tolerance was met
```

## RobustAverageRewardSolution

```python
@dataclass(frozen=True)
class RobustAverageRewardSolution:
```

Return container for `solve_robust_average_reward`.

Fields:

```text
gain        robust average reward g
bias        relative value u, normalized so u[0] = 0
residual    numerical residual of T_1(u) = u + g*1
iterations  number of outer iterations
converged   whether the requested tolerance was met
```

## solve_robust_discounted_value

```python
def solve_robust_discounted_value(
    kernel, reward, gamma, spec,
    tolerance=1e-8, dual_tol=1e-10, max_iterations=10000,
):
```

Solves the discounted robust Bellman equation:

```text
V = T_gamma(V)
```

It returns the complete discounted value `V`, but internally iterates a
centered relative vector `h`. This is faster when `gamma` is close to one.

The identity used is:

```text
T_gamma(h + c*1) = T_gamma(h) + gamma*c*1
```

So if

```text
T_gamma(h) = h + constant*1
```

then

```text
V = h + constant/(1-gamma) * 1
```

Loop variables:

```text
h             centered discounted relative value
bellman_h     T_gamma(h)
increment     bellman_h - h
constant      midpoint of min(increment) and max(increment)
value         h + constant/(1-gamma)
scaled_value  (1-gamma)*h + constant
```

Stopping:

```text
relative_residual = max_s abs(increment[s] - constant)
full_residual     = max_s abs(T_gamma(value)[s] - value[s])
residual          = max(relative_residual, full_residual)
```

Return: `RobustDiscountedValueSolution`.

Experiment use: `run.evaluate_sample` calls this on empirical `P_hat`, then
compares `scaled_value` with the population robust gain.

## solve_robust_average_reward

```python
def solve_robust_average_reward(
    kernel, reward, spec,
    tolerance=1e-8, dual_tol=1e-10, max_iterations=10000,
):
```

Solves the average-reward robust Bellman equation:

```text
T_1(u) = u + g*1
```

Here the unknowns are:

```text
g = scalar robust average reward
u = relative value / bias, defined up to an additive constant
```

Loop variables:

```text
u_iterate  raw vector being iterated
u_previous previous raw vector
u_iterate  T_1(u_previous)
increment  u_iterate - u_previous
change     span(increment)
```

Why use span? At convergence, the increment should be the same in every state:

```text
increment approximately equals g*1
```

Its common value is the gain, so the increment itself should not go to zero.
Only the difference between its largest and smallest entry should go to zero.

When the span is small, the solver extracts:

```text
g = midpoint of min(increment) and max(increment)
u = u_iterate - u_iterate[0]
```

Then it checks:

```text
residual = max_s abs(T_1(u)[s] - u[s] - g)
```

Return: `RobustAverageRewardSolution`.

Experiment use: `run.population_truth` calls this on the population `P`. The
returned `gain` is the reference value called `gain_true` in the result files.

## How run.py Uses This Module

The experiment flow is:

```text
build environment -> P, R
build_model_specs -> eight ModelSpec objects
population_truth:
    solve_robust_average_reward(P, R, spec)
    -> reference gain

for each n and replicate:
    gamma_n = 1 - 1/sqrt(n)
    for each uncertainty family (KL, f2, TV, Wasserstein):
        sampling_seed(family_seeds[family], case, n, replicate) -> seed
        sample_kernel(P, n, seed) -> P_hat
        for each rectangularity (SA, S):
            solve_robust_discounted_value(P_hat, R, gamma_n, spec)
            -> scaled_value
            error = max_s abs(scaled_value[s] - reference_gain)
```

One worker task is one `(case, n, replicate)` and includes all eight models.
It samples four independent empirical kernels using the configured family seeds;
only the SA/S pair within a family shares its kernel. This is separate from the
row batching inside the Bellman helpers.

## Quick Checks

Useful targeted test command:

```bash
/opt/miniconda3/envs/dr-amdp/bin/python3 -m pytest -q \
  tests/test_general_sa.py tests/test_operator_comparison.py tests/test_pipeline.py
```

For runtime debugging, separate:

```text
inner operator cost
outer iteration count
number of (case,n,replicate) tasks
worker count
```

High `n` makes `gamma_n` close to one. The centered discounted solver avoids
the largest slowdown from directly iterating the complete value offset.
