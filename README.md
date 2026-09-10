# DR-AMDP Numerical Experiments

This repository contains the numerical experiments for *Distributionally Robust Average-Reward Reinforcement Learning: Finite-Sample Guarantees under Weak Communication*. It evaluates the value-estimation component of Algorithm 2 under eight combinations of rectangularity and ambiguity set.

## Running the Experiments

```bash
conda activate dr-amdp

python run.py --config configs/hard-instance.json
python run.py --config configs/large-scale.json

python run.py --config configs/hard-instance.json --smoke
python run.py --config configs/large-scale.json --smoke
```

The default commands run the complete experiments and generate all plots. The `--smoke` flag runs a reduced experiment in a temporary directory. Use `--workers 4` to set the number of worker processes or `--output results/my-run` to select a separate output directory.

## Repository Structure

```text
run.py                         Main entry point: configuration, environments, models, sampling, and solvers
environments.py               Nominal MDP generators
robust_bellman.py              Eight robust models, Bellman backups, and value solvers
sampling.py                    Samples n transitions independently for each (s,a) to construct P_hat
seeding.py                     Derives a sampling seed for each case, n, and trial
results.py                     Shared CSV output, aggregation, slope fitting, and plotting
configs/
  hard-instance.json           Configuration for the hand-crafted 2-state, 2-action environment
  large-scale.json             Configuration for the random 20-state, 30-action environment
results/
  hard-instance/
    data/                      Data in the shared output format
    graph/                     Eight error plots
  large-scale/
    data/                      Data with the same filenames and CSV columns
    graph/                     Plots with the same names and layout
```

Both experiments use the same `run.py` pipeline with different configuration files. After constructing an environment, they share the same model-building, kernel-sampling, discounted/average-reward solving, aggregation, and plotting code.

## Experiment Configurations

| Parameter | hard-instance | large-scale |
| --- | --- | --- |
| `environment.type` | `hard`: hand-crafted transitions and rewards | `garnet`: randomly generated once and then fixed |
| Number of states / actions | 2 / 2 | 20 / 30 |
| Nominal MDPs | `p_values = [0.1, 0.5, 0.9]`, giving three cases | `instance_seeds = [20260828]`, giving one case |
| KL / f2 radius | Fixed at 0.01 | Computed from the smallest positive probability in each true kernel |
| TV / W2 radius | 0.1 | 0.1 |
| Sample size `n` per `(s,a)` | 20 values from 10 to 100000 | 30 values from 100 to 100000 |
| Trials per `n` | 30 | 20 |
| Points used to fit slopes | `n >= 1000` | `n >= 100`, which includes all points |

A `case` is one fixed nominal MDP. The three hard-instance cases correspond to three values of `p`; a Garnet case is identified by its environment seed. Adding another `p` value or environment seed adds another curve to every model plot.

Experiment parameters are controlled by the JSON files. When changing the environment parameters of an existing experiment, use a new configuration `name` or a separate output directory so that the previous fixed environment remains available.

## Environment Construction

The common entry point is [build_cases()](environments.py). Each case contains transition and reward arrays `P` and `R`, both with shape `(S,A,S)`.

### Hard Instance

The implementation is in [HardInstance.transition](environments.py) and [HardInstance.reward](environments.py). Both actions use the same true transition rows:

```text
P(next_state | state=0, action=a) = (1-p, p)
P(next_state | state=1, action=a) = (p, 1-p)
```

The rewards are `r(0,a,x)=1` and `r(1,a,x)=0`. Although the true transition rows are identical across actions, each row is sampled independently, so their empirical estimates generally differ. Varying `p` reveals how the transition structure affects error convergence.

### Garnet

The implementation is in [make_garnet()](environments.py). For each `(s,a)`, the transition row is sampled from `Dirichlet(1,...,1)` and a scale `sigma` is sampled from `Uniform(0,1)`. Each reward is initially `sigma(s,a)*Z`, where `Z` is standard normal. The complete reward array is then min-max scaled to `[0,1]`.

Transitions and rewards are generated only when the nominal MDP is created. All later trials sample from the same fixed `P`. A 2-state, 2-action Garnet remains a small random Garnet; it is not equivalent to the hand-crafted hard instance because the two environments use different rules for generating both `P` and `R`.

## Robust Models and Dual Problems

[build_model_specs()](run.py) calls [make_spec()](robust_bellman.py) for each nominal case and constructs all eight combinations in `SA/S x KL/f2/TV/W2`. The models share the same true `P` and `R`, and all models within a trial share the same empirical kernel `P_hat`.

| Manuscript result | Model | Dual variables and numerical method | Implementation |
| --- | --- | --- | --- |
| Lemma 1 | SA-KL | `lambda`; scalar optimization | `kl_sa_dual()` |
| Lemma 2 | S-KL | `phi, lambda`; constrained optimization | `kl_s_dual()` |
| Lemma 3 | SA-fk | `theta`; scalar optimization | `fk_sa_dual()` |
| Lemma 4 | S-fk | `phi, theta`; constrained optimization | `fk_s_dual()` |
| Lemma 5 | SA-TV | `mu`; dual linear program | `tv_sa_dual()` |
| Lemma 6 | S-TV | `phi, mu`; dual linear program | `tv_s_dual()` |
| Lemma 7 | SA-Wasserstein | `lambda` and auxiliary variables; dual linear program | `wasserstein_sa_dual()` |
| Lemma 8 | S-Wasserstein | `phi, lambda` and auxiliary variables; dual linear program | `wasserstein_s_dual()` |

All eight functions are implemented in [robust_bellman.py](robust_bellman.py) from the dual forms in Section 3.4, Lemmas 1-8, of the manuscript.

### What Does One Dual Function Solve?

A dual function solves one **local optimization problem inside a single Bellman backup**. It does not solve the complete discounted MDP or average-reward MDP. Its inputs are the nominal transition probabilities `p` and the one-step return `z` induced by the current value vector. Its output is one scalar: the worst-case one-step value for a fixed `(s,a)` or a fixed `s`.

`robust_bellman_backup()` first computes

```text
z[s,a,x] = reward[s,a,x] + gamma * value[x]
```

It then follows one of two paths:

```text
SA-rectangular:
    for each action a at a fixed state s:
        action_value[a] = *_sa_dual(P[s,a,:], z[s,a,:], ...)
    backup[s] = max(action_value)

S-rectangular:
    for a fixed state s:
        backup[s] = *_s_dual(P[s,:,:], z[s,:,:], ...)
```

One call to `*_sa_dual()` therefore fixes one `(s,a)`, finds the worst transition within that action's ambiguity set, and returns the resulting scalar action value. The Bellman backup subsequently maximizes over actions.

One call to `*_s_dual()` fixes one state `s`, jointly optimizes the action distribution `phi` and the dual variables for the selected ambiguity family, and directly returns the scalar Bellman value at that state. The actions cannot be optimized independently because they share one S-rectangular ambiguity budget.

| Function | Fixed by one call | Optimization variables | SciPy solver | Return value |
| --- | --- | --- | --- | --- |
| `kl_sa_dual()` | `(s,a)` | One `lambda` | `minimize_scalar` | Worst-case SA-KL value for that action |
| `kl_s_dual()` | `s` | `phi` and one shared `lambda` | `minimize` with SLSQP | S-KL Bellman value for that state |
| `fk_sa_dual()` | `(s,a)` | One `theta` | `minimize_scalar` | Worst-case SA-fk value for that action |
| `fk_s_dual()` | `s` | `phi` and one `theta` per action | `minimize` with SLSQP | S-fk Bellman value for that state |
| `tv_sa_dual()` | `(s,a)` | Single-action TV LP variables | Calls the single-action form of `tv_s_dual()` | Worst-case SA-TV value for that action |
| `tv_s_dual()` | `s` | `phi`, `mu`, and span auxiliaries | `linprog` with HiGHS | S-TV Bellman value for that state |
| `wasserstein_sa_dual()` | `(s,a)` | Single-action Wasserstein LP variables | Calls the single-action form of `wasserstein_s_dual()` | Worst-case SA-Wasserstein value for that action |
| `wasserstein_s_dual()` | `s` | `phi`, `lambda`, and transport auxiliaries | `linprog` with HiGHS | S-Wasserstein Bellman value for that state |

For example, if an MDP has `S` states and `A` actions, one SA-KL Bellman backup calls `kl_sa_dual()` exactly `S*A` times and combines the results into a vector of length `S`. One S-KL Bellman backup instead calls `kl_s_dual()` exactly `S` times because each call jointly handles all actions at one state.

The outer solvers handle the complete problem. `solve_robust_discounted_value()` repeatedly applies the discounted backup until the value vector stabilizes. `solve_robust_average_reward()` repeatedly applies the average-reward backup until the span of consecutive increments is sufficiently small. In short, a dual function solves one step, `robust_bellman_backup()` assembles all statewise results, and a `solve_*()` function iterates the backup to a fixed point.

### Numerical Formulations

S-KL/TV and S-Wasserstein use shared statewise budgets. S-fk uses a dual-norm coefficient:

```text
S-KL/TV budget          = A * delta
S-fk coefficient        = A^(1/k) * (1 + k*(k-1)*delta)^(1/k)
S-Wasserstein budget    = A * delta^ell
```

KL and fk are restricted to the nominal support. TV and Wasserstein retain all target states.

The scalar duals use SciPy bounded scalar optimization. S-KL and S-fk use SLSQP with analytical gradients. TV and Wasserstein use HiGHS linear programs.

The TV programs use lower endpoint, upper endpoint, and span variables to represent the span terms in Lemmas 5 and 6. The Wasserstein programs use `transport_envelope[a,x]` to represent the finite-state infimum in Lemmas 7 and 8:

```text
transport_envelope[a,x] <= phi[a] * z[s,a,y] + lambda * rho(x,y)^ell
for every a, x, y
```

These are implementation auxiliaries for the linear programs, not additional manuscript notation, and they do not use the relative-value symbol `u`. The SA-TV and SA-Wasserstein implementations reuse the corresponding S-rectangular LP with a single action.

The current ground metric is

```text
rho(x,y) = 0                 if x == y
rho(x,y) = ground_distance   if x != y
```

Wasserstein models are solved from their own dual forms. The fk search interval uses the compact-set bound from Appendix Lemma 13. The experiment configurations use `k=2`.

## Bellman Operator and Solver Notation

The common Bellman entry point is

```python
robust_bellman_backup(V, P, r, gamma, spec, dual_tol)
```

It evaluates the manuscript's discounted robust optimal Bellman operator. Setting `gamma=1` evaluates the average-reward operator. The function returns only a numerical vector of shape `(S,)`. The environment must supply a reward array with shape `(S,A,S)`; the solver does not broadcast lower-dimensional reward arrays.

Each local dual objective is positively shifted and scaled to improve numerical conditioning, and its value is transformed back afterward. The outer solvers still iterate the complete, unnormalized value vector.

| Manuscript notation | Code name and meaning |
| --- | --- |
| `P`, `p[s,a,x]` | Full array `P` and local dual input `p`; an empirical `P_hat` uses the same interface |
| `r[s,a,x]` | Local solver array `r`; `R` is the same reward array in environments and stored results |
| `V`, `z[s,a,x]` | `V` and `z`, where `z = r + gamma*V`; `z_normalized` is used only for local conditioning |
| `delta` | Dual-function argument `delta`, supplied by the configuration field `radius` |
| `phi`, `lambda`, `theta`, `mu` | Code variables `phi`, `lam`, `theta`, and `mu`; `lambda` is a Python keyword |
| `k`, `k_star` | `k_star = k/(k-1)`; `ModelSpec.f_k` stores the exponent `k` |
| `ell`, `rho(x,y)` | `ell` is `wasserstein_order`; `ground_distance` is the off-diagonal distance |
| `S`, `A` | `num_states` and `num_actions`; lowercase `s,a,x,y` are indices |
| `V_gamma_star`, `(1-gamma)*V_gamma_star` | `value` and `scaled_value` in a discounted solution |
| `g_delta_star`, `u_delta_star` | `gain` and `bias` in an average-reward solution; local variables are `g` and `u` |

This README uses the phrases discounted robust operator, average-reward robust operator, and nominal operator to keep the three operators distinct. Optimization vectors are named `dual_variables`, while `*_index` and `*_start` identify array positions. Numerical tolerances `tolerance` and `dual_tol` are unrelated to the manuscript's statistical error `epsilon`.

## Ambiguity Radii

The configuration can provide a radius directly through `radius`. For KL and f2, `radius_fraction_of_assumption_bound` instead selects a fraction of the manuscript's basic Assumption bound.

The large-scale configuration uses a fraction of 0.5, giving the following SA-rectangular radii:

```text
SA-KL radius = -0.5 * log(1 - p_min)
SA-f2 radius = p_min / 4
```

The S-rectangular radii are the corresponding values divided by the number of actions `A`. These values come from the upper bounds in the basic Assumption; they are not the stricter conditions required by every theorem.

The `lambda=0` endpoint in Lemma 1 is interpreted as a right limit:

```text
as lambda decreases to 0:
    -lambda*delta - lambda*log(E_p[exp(-z/lambda)])
    -> min z(x) over states with p(x) > 0
```

The implementation therefore never substitutes zero directly into the exponential expression. Multiple states may attain the minimum, and the minimum is taken only over the nominal support. This agrees with the [KL dual derivation and endpoint discussion by Hu and Hong](https://jeffhonglab.github.io/uploads/papers/preprints/report/HuHong2013_technicalreport.pdf) after replacing their maximized payoff by `-z`.

When `delta=0`, the Bellman entry point returns the nominal backup directly. Lemmas 1-8 themselves state the results for `delta>0`.

## Experiment Workflow

The common experiment driver is [run_experiment()](run.py), and [evaluate_sample()](run.py) processes one empirical kernel:

1. `build_cases()` or `load_cases()` creates or loads fixed `P` and `R` arrays. `build_model_specs()` creates eight models per case. Radii do not change with `n` or the trial index.
2. `population_truth()` calls `solve_robust_average_reward(P, R, spec)` to compute the robust average reward `g_delta_star` under the true kernel for each `(case, model)`. This is the error benchmark.
3. `sampling_seed()` fixes the trial seed. `sample_kernel()` draws `n` transitions independently for each `(s,a)`, producing `P_hat=counts/n`. The total sample count is `n*S*A`, and no smoothing is applied.
4. The discount factor is `gamma_n=1-n^(-1/2)`. Each of the eight models calls `solve_robust_discounted_value(P_hat, R, gamma, spec)`.
5. The solver repeatedly calls `robust_bellman_backup()`. Immediate rewards enter every dual objective through `r(s,a,x)+gamma*V(x)`. The average-reward solver uses `gamma=1`.
6. The solvers follow the direct iteration structure used by `DR_AMDP`. The iteration index is `j`, which avoids confusion with the fk exponent `k`.

   The discounted solver uses

   ```text
   V[0] = 0
   V[j+1] = discounted_robust_operator(V[j])
   stop when max_abs(V[j+1] - V[j]) <= tolerance
   ```

   It returns `scaled_value=(1-gamma)*V`. The average-reward solver uses

   ```text
   u[0] = 0
   u[j+1] = average_reward_robust_operator(u[j])
   stop when span(u[j+1] - u[j]) <= tolerance
   ```

   This produces numerical approximations of `g_delta_star` and `u_delta_star`. The internal `u_iterate` vector is translated to satisfy `u[0]=0` only when constructing the output. The implementation does not use reference-state acceleration or relaxed iteration.
7. `evaluate_sample()` records the error

   ```text
   error = max over states s of abs((1-gamma_n)*V_hat[s] - g_delta_star)
   ```

8. [summarize()](results.py) averages the error across trials with the same `(model,case_id,n)`. [plot_results()](results.py) plots these means and log-log fitted lines without confidence intervals.

`solver.dual_tol` controls the inner optimizer, while `solver.tolerance` controls the outer iteration. Scalar solvers use a parameter tolerance, SLSQP uses an objective/optimality tolerance, and HiGHS uses feasibility and optimality tolerances with lower limits of `1e-10` and `1e-12`, respectively. These settings are not rigorous Bellman error certificates.

The reported `residual` is the numerical inconsistency obtained by substituting the solution back into the Bellman operator. The average-reward solver also checks the increment span. An optimizer failure or failure of the outer iteration to converge is reported as an error.

The complete hard-instance experiment produces 1,800 empirical kernels, 14,400 model-result rows, and 480 aggregated points. The complete large-scale experiment produces 600 empirical kernels, 4,800 model-result rows, and 240 aggregated points. Each experiment produces eight plots.

## Outputs

Every `results/<name>/data/` directory uses the same files:

| File | Contents |
| --- | --- |
| `instance.npz` | Fixed true `P` and `R`; the first dimension is the case, as in `P[case_index,s,a,x]` |
| `truth.json` | The true-kernel `g_delta_star` for every case and model |
| `samples.npz` | Complete transition counts and the complete scaled value for every model and sample |
| `raw_results.csv` | Radius, truth, maximum statewise error, and solver results for every `(case,n,trial,model)` |
| `summary_results.csv` | Mean, sample standard deviation, and slope for every `(model,case,n)`; this is the plotting input |
| `slope_results.csv` | Log-log OLS slope, intercept, and `R^2` for every `(model,case)` curve |

New results use `schema_version=2`. They retain `average_residual` and `discounted_residual` and remove the former `gain_lower/upper`, `oracle_gap`, `average_oracle_gap`, and `error_numerical_bound` fields. Existing results are not recomputed automatically. On a new run, the truth cache is invalidated by the solver source hash and records the updated computation method.

The two experiments use identical raw CSV columns. Use `case_id` to distinguish environments. `hard_p` is empty for Garnet cases, and `instance_seed` is empty for hard-instance cases. Complete state vectors are stored in NPZ rather than in two-state-specific columns such as `estimate_state0/1`:

```python
import numpy as np

with np.load("results/hard-instance/data/samples.npz") as samples:
    # sample_index and model_index come from the corresponding raw_results.csv row.
    counts = samples["counts"][sample_index]                    # (S,A,S)
    scaled_value = samples["scaled_value"][sample_index, model_index]  # (S,)
```

Each `graph/` directory contains `sa_kl.png`, `sa_fk.png`, `sa_tv.png`, `sa_wasserstein.png`, `s_kl.png`, `s_fk.png`, `s_tv.png`, and `s_wasserstein.png` as 600-dpi PNG files. Every plotted point first takes the maximum error over states and then averages that error over repeated trials.

Fitted lines span the complete plotted sample-size range. The hard-instance slope still uses only points with `n >= 1000`, so the fitted segment below 1000 is an extrapolation and does not affect the slope. Hard-instance fitted lines use the same color as the points for each `p`; large-scale plots use black fitted lines. Legends show mean points and slopes but omit environment seeds.

The general solver currently evaluates the value-estimation component of Algorithm 2 and does not return a learned policy. The empirical slopes are intended for comparison with the theoretical rates in the manuscript.
