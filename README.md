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
robust_bellman.py              Eight robust models, Bellman operator evaluations, and value solvers
sampling.py                    Samples n transitions independently for each (s,a) to construct P_hat
seeding.py                     Derives a sampling seed for each uncertainty family, case, n, and trial
results.py                     Shared CSV output, aggregation, slope fitting, and plotting
configs/
  hard-instance.json           Three-state weakly communicating environments at p=0.2, 0.5, 0.8
  large-scale.json             20-state, 30-action environment with 4 transient states and a 16-state core
results/
  hard-instance/
    data/                      Data in the shared output format
    graph/                     Eight square error plots
  large-scale/
    data/                      Data with the same filenames and CSV columns
    graph/                     Eight square error plots
```

Both experiments use the same `run.py` pipeline with different configuration files. After constructing an environment, they share the same model-building, kernel-sampling, discounted/average-reward solving, aggregation, and plotting code.

## Experiment Configurations

| Parameter | hard-instance | large-scale |
| --- | --- | --- |
| `environment.type` | `hard`: hand-crafted transitions and rewards | `weakly_communicating_garnet`: structured random transitions and fixed random rewards |
| Number of states / actions | 3 / 2 | 20 / 30 |
| State structure | Transient `{0}`; closed communicating core `{1,2}` | Transient `{0,1,2,3}`; closed communicating core `{4,...,19}` |
| Nominal MDPs | `p_values = [0.2, 0.5, 0.8]`, giving three cases | `instance_seeds = [20260828]`, giving one case |
| KL / chi^2 radius | Fixed at 0.01 | Computed from the smallest positive probability in each true kernel |
| TV / Wasserstein radius | 0.1 | 0.1 |
| Sample size `n` per `(s,a)` | 20 values from 10 to 100000 | 30 values from 100 to 100000 |
| Trials per `n` | 30 | 20 |
| Points used to fit slopes | `n >= 1000` | `n >= 100`, which includes all points |

A `case` is one fixed nominal MDP. Each hard-instance case uses a different state-0 self-loop probability `p`; a Garnet case is identified by its environment seed. Each case contributes one curve to every model plot.

Experiment parameters are controlled by the JSON files. When changing the environment parameters of an existing experiment, use a new configuration `name` or a separate output directory so that the previous fixed environment remains available.

`sampling.family_seeds` sets four distinct, fixed sampling seeds: KL `20260828`, chi^2 (`fk`) `20260829`, TV `20260830`, and Wasserstein `20260831`. Each family draws its own empirical kernel for every `(case,n,trial)`. SA and S within that family share the kernel. Changing worker count does not change these samples. The nominal environment seed is separate and remains fixed.

## Environment Construction

The common entry point is [build_cases()](environments.py). Each case contains transition and reward arrays `P` and `R`, both with shape `(S,A,S)`.

### Hard Instance

The implementation is in [HardInstance.transition](environments.py) and [HardInstance.reward](environments.py). It adapts the nominal MDP in [Figure 2(b) of *On Convergence of Average-Reward Q-Learning in Weakly Communicating Markov Decision Processes*](https://arxiv.org/html/2408.16262v1#S3.F2): replace the state-0 self-loop probability `0.9` by `p`, and normalize the rewards to `[0,1]`. State order is `(0,1,2)`; action indices `0,1` mean `solid,dashed`.

| State | Action | `P(next_state | state, action)` | `r(state, action)` |
| --- | --- | --- | --- |
| 0 | solid | `(p, 1-p, 0)` | 0 |
| 0 | dashed | `(p, 0, 1-p)` | 0 |
| 1 | solid | `(0, 1, 0)` | 1 |
| 1 | dashed | `(0, 0, 1)` | 5/6 |
| 2 | solid | `(0, 0, 1)` | 1 |
| 2 | dashed | `(0, 1, 0)` | 5/6 |

`HardInstance.reward` applies the same affine conversion `(r_original+5)/6` to all original rewards `-5,1,0`, giving `0,1,5/6`. It repeats each `r(s,a)` over all next states to form `R[s,a,x]`. The resulting rewards satisfy the manuscript's `[0,1]` convention. For any fixed `p`, this positive affine transformation preserves optimal policies and divides the estimation errors by six relative to the unnormalized rewards at that same `p` (up to numerical solver error).

`HardInstance.stay_probability` is `p`, the probability of staying at state 0, not the probability of leaving it. Every action exits with probability `1-p`, so the probability of still being there after `t` transitions is `p^t`. For each configured `p=0.2,0.5,0.8`, state 0 is therefore transient. After entering `{1,2}`, no action returns to 0. The dashed action connects states 1 and 2, while choosing solid at both states creates two recurrent classes. All three nominal MDPs are weakly communicating but not unichain. The source example uses `p=0.9`; all three configured cases are parameterized variants.

Only the two rows at state 0 are stochastic; the four core rows remain exact after multinomial sampling. We borrow the nominal environment, **not** the source paper's Q-learning experiment: `evaluate_sample()` still draws `n` independent transitions per `(s,a)` and estimates the robust gain using discounted values. There is no single-trajectory behavior policy or initial-state-only error; the error remains the maximum over all three states.

For the configured divergence radii, `p_min=min(p,1-p)>=0.2`, `A=2`, and `delta=0.01` satisfy the manuscript's basic bounds for all three cases. The tightest SA/S KL limits are approximately `0.22314/0.11157`, and the tightest SA/S chi^2 limits are `0.1/0.05`. TV/Wasserstein do not preserve nominal support. Replacing both state-0 rows by `(1,0,0)` costs `1-p>=0.2` per row in TV distance, so this particular kernel is outside both the SA balls of radius `0.1` and the S ball of total budget `2*0.1`. This does not imply that every kernel in a metric ball preserves nominal weak communication; the manuscript's metric constant-gain result uses positive radius rather than that preservation property.

### Structured Garnet (Large Scale)

[make_weakly_communicating_garnet()](environments.py) constructs the nominal kernel from the partition and action split in `configs/large-scale.json`. The 20 states are divided into transient states `T={0,1,2,3}` and core `C={4,...,19}`. The core has two regions, `C1={4,...,11}` and `C2={12,...,19}`; these are not separate closed classes of the MDP because global actions connect them.

| Current state | Actions | Allowed next states and total probability |
| --- | --- | --- |
| `s in T` | All 30 | Probability `p=0.5` stays somewhere in `T`; probability `1-p=0.5` enters `C` |
| `s in C1` | Local actions `0,...,14` | Probability 1 stays within `C1` |
| `s in C2` | Local actions `0,...,14` | Probability 1 stays within `C2` |
| `s in C` | Global actions `15,...,29` | Probability 1 stays within the whole `C` |

For each `(s,a)`, each conditional distribution on an allowed set of size `m` is drawn independently as `q=0.8*z+0.2/m`, with `z~Dirichlet(1,...,1)`. A transient row concatenates `p*u` on `T` and `(1-p)*v` on `C`. Core rows assign zero probability to `T`; local rows also assign zero probability to the other core region. The mixing weight is `environment.uniform_mix=0.2`, and `environment.transient_stay_probability=0.5` means staying in the **set** `T`, not staying at a single state.

Under every policy, the probability of remaining in `T` for `t` transitions is `p^t`, and the core cannot return to `T`. Thus every state in `T` is transient. Always choosing a global action makes all 16 core states communicate. Always choosing a local action instead produces two recurrent classes, `C1` and `C2`. The nominal MDP is therefore weakly communicating but not unichain.

The minimum positive transition probability is at least `0.5*0.2/16=0.00625`. Forbidden transitions remain exactly zero. This floor is part of the **nominal environment generator**, not a smoothing operation on empirical data: trials still use `P_hat=counts/n`. KL/chi^2 radii are recomputed from the generated true kernel through [build_model_specs()](run.py). TV and Wasserstein still permit transitions outside nominal support; the core/transient restrictions are not imposed on their adversary.

Rewards are preserved exactly from the original dense Garnet with the same dimensions and instance seed. [make_garnet()](environments.py) replays the original full-support Dirichlet draw, then draws `sigma(s,a)~Uniform(0,1)` and `sigma(s,a)*Z(s,a,x)` with standard-normal `Z`; the complete reward array is min-max scaled to `[0,1]`. The structured generator retains that `R` and its scaling metadata and replaces only `P`, using a separate seed derived by `derive_stable_seed(instance_seed, "weakly-communicating-garnet-v1")`. No old output file is needed to reproduce the rewards.

Transitions and rewards are generated once per nominal case and remain fixed across trials. The `--smoke` preset retains this structure at 5 states and 3 actions: `T={0}`, `C1={1,2}`, `C2={3,4}`, one local action and two global actions. The original dense `make_garnet()` remains available for reproducing the earlier environment; it is no longer the configured large-scale transition model.

## Robust Models and Bellman Problems

[build_model_specs()](run.py) constructs the eight combinations in `SA/S x KL/f2/TV/W2`. All models share the true `P,R`. Within a trial, KL, f2, TV, and Wasserstein use independently sampled empirical kernels; only the SA/S pair within each family shares `P_hat`.

The production operator uses the validated fast algorithms from `dea267a`, with direct outer value iterations. See the [solver guide](docs/robust_bellman.md) for the methods, notation, and a short timing check.

| Model | Method used by the operator |
| --- | --- |
| SA-KL | Batched exponential tilting and scalar root search |
| S-KL | Shared payoff target with KL projections |
| SA-chi^2 | Batched active-set formula |
| S-chi^2 | Shared payoff target with chi^2 projections |
| SA-TV | Sorted probability-mass transfer |
| S-TV | Shared payoff target with TV projections |
| SA-Wasserstein | Exact reduction to TV for the configured discrete metric |
| S-Wasserstein | The same reduction with a shared budget |

There is one public operator entry point, `robust_bellman_operator()`. It calls only the batched helpers needed for these models; there are no separate `*_dual()` interfaces or general-k optimization branches. The config/model names `sa_fk` and `s_fk` are retained for result compatibility, but the displayed model is chi^2 because only `k=2` is supported.

The five inner numerical helpers and operator flow are restored from the validated fast revision `dea267a`, before the lemma-based rewrite. The current public names and strict reward shape are retained. The discounted solver uses the same centered relative-value recovery as the fast revision; the average-reward solver directly iterates the raw gain/bias sequence. The later generic scalar/SLSQP/LP abstractions are not used.

The implementation no longer hands Lemmas 1-8 to generic scalar/SLSQP/LP solvers. It still solves the same robust problems: KL and the S-rectangular projection algorithms use primal/dual relationships to bound their numerical values. Removing the old functions does not discard those mathematical relationships. The historical dual implementation is loaded only by validation tools.

### Local Problems Within the Operator

For a given value vector, form `z[s,a,x] = r[s,a,x] + gamma*V[x]`.

- SA-rectangular: solve the worst-case expectation for each `(s,a)`, then maximize over actions at each state.
- S-rectangular: solve one joint problem per state, with a shared ambiguity budget and a randomized action distribution.

For S-rectangular models the equivalent minimax formulation is

```text
max over action distributions phi:
    min over jointly feasible q: sum_a phi[a] * (q[a] @ z[a])

= min over jointly feasible q: max_a (q[a] @ z[a])
```

The implementation searches for a common payoff target and the least divergence needed to lower each action to that target. This computes the same optimal value without imposing a deterministic policy. The operator does not return a policy.

### Budgets and Support

```text
S-KL/f2/TV budget       = A * delta
S-Wasserstein budget    = A * delta^ell
```

KL and chi^2 restrict `q` to the support of `p`. TV and Wasserstein can move mass into target states with zero nominal probability. Here `TV(q,p) = 0.5*sum(abs(q-p))`, and `chi^2(q,p) = 0.5*sum((q-p)^2/p)` on the nominal support.

The configured ground metric is zero on the diagonal and `ground_distance` elsewhere. For this metric, exactly,

```text
W_ell(q,p)^ell = ground_distance^ell * TV(q,p)
SA effective TV radius = (delta/ground_distance)^ell
S effective TV budget  = A * (delta/ground_distance)^ell
```

This eliminates transport LPs without changing the answer. The reduction does not apply to an arbitrary ground metric. Experiments use `k=2`, `ell=2`, and `ground_distance=1`. Other `fk` exponents are rejected explicitly.

## Bellman Operator and Solver Notation

The common entry point is

```python
robust_bellman_operator(V, P, r, gamma, spec, dual_tol)
```

It returns only a numerical vector of shape `(S,)`. Setting `gamma=1` evaluates the average-reward operator. The environment must supply both `P` and `r` with shape `(S,A,S)`; rewards are not implicitly broadcast.

Within an operator evaluation, the historical calculation removes the common value offset and restores it in the result. KL routines additionally normalize their own payoff rows. There is no extra global payoff-rescaling wrapper. The discounted solver also centers its outer iterate: the centered vector is a discounted relative value used to recover the complete `V`, not the average-reward bias.

| Symbol | Code meaning |
| --- | --- |
| `P, p` | Full transition kernel and local probability rows; the empirical kernel uses the same interface |
| `r, R` | The same next-state-dependent reward array |
| `V, z` | Discounted value vector and one-step return `r+gamma*V` |
| `delta` | `ModelSpec.radius`; not a statistical error tolerance |
| `phi` | Action probability vector in the mathematical S-rectangular problem; implicit in the specialized solver |
| `lambda` | KL divergence multiplier used in the derivation of exponential tilting |
| `target, beta, psi` | Auxiliary payoff threshold, projection multiplier, and projection dual value; defined in the solver guide |
| `k` | Fixed at 2 for the chi^2 models |
| `ell, rho` | Wasserstein order and ground metric |
| `value, scaled_value` | Numerical `V_gamma_star` and `(1-gamma)*V_gamma_star` |
| `gain, bias` | Numerical `g_delta_star, u_delta_star`, with `bias[0]=0` |
| `j` | Outer iteration index, unrelated to the fk exponent `k` |

## Ambiguity Radii

The configuration can provide a radius directly through `radius`. For KL and chi^2, `radius_fraction_of_assumption_bound` instead selects a fraction of the manuscript's basic Assumption bound.

The large-scale configuration uses a fraction of 0.5, giving the following SA-rectangular radii:

```text
SA-KL radius = -0.5 * log(1 - p_min)
SA-chi^2 radius = p_min / 4
```

The S-rectangular radii are the corresponding values divided by the number of actions `A`. These values come from the upper bounds in the basic Assumption; they are not the stricter conditions required by every theorem.

The `lambda=0` endpoint in Lemma 1 is interpreted as a right limit:

```text
as lambda decreases to 0:
    -lambda*delta - lambda*log(E_p[exp(-z/lambda)])
    -> min z(x) over states with p(x) > 0
```

The implementation therefore never substitutes zero directly into the exponential expression. Multiple states may attain the minimum, and the minimum is taken only over the nominal support. This agrees with the [KL dual derivation and endpoint discussion by Hu and Hong](https://jeffhonglab.github.io/uploads/papers/preprints/report/HuHong2013_technicalreport.pdf) after replacing their maximized payoff by `-z`.

When `delta=0`, the local bounds reduce to nominal expectations and the Bellman entry point returns their action maximum, up to floating-point roundoff. Lemmas 1-8 themselves state the results for `delta>0`.

## Experiment Workflow

The common experiment driver is [run_experiment()](run.py), and [evaluate_sample()](run.py) processes one `(case,n,trial)` with four independently sampled kernels:

1. `build_cases()` or `load_cases()` creates or loads fixed `P` and `R` arrays. `build_model_specs()` creates eight models per case. Radii do not change with `n` or the trial index.
2. `population_truth()` calls `solve_robust_average_reward(P, R, spec)` to compute the robust average reward `g_delta_star` under the true kernel for each `(case, model)`. This is the error benchmark.
3. `sampling_seed()` derives one trial seed from each family's configured seed. `sample_kernel()` draws `n` transitions independently for each `(s,a)`, producing that family's `P_hat=counts/n`. The sample count is `n*S*A` per family, or `4*n*S*A` across all four families, and no smoothing is applied.
4. The discount factor is `gamma_n=1-n^(-1/2)`. Each of the eight models calls `solve_robust_discounted_value(P_hat, R, gamma, spec)` using its family's empirical kernel.
5. The solver repeatedly calls `robust_bellman_operator()`. Immediate rewards enter every dual objective through `r(s,a,x)+gamma*V(x)`. The average-reward solver uses `gamma=1`.
6. The solvers repeatedly evaluate the same Bellman operator, but use different outer variables. The iteration index is `j`, which avoids confusion with the fk exponent `k`.

   The discounted solver uses

   ```text
   h[0] = 0
   y = discounted_robust_operator(h[j])
   c = midpoint of y - h[j]
   stop when max_abs(y - h[j] - c) <= tolerance
   recover V = h[j] + c/(1-gamma)
   ```

   It returns `value=V` and `scaled_value=(1-gamma)*V`. The average-reward solver uses

   ```text
   U[0] = 0
   U[j+1] = average_reward_robust_operator(U[j])
   stop when span(U[j+1] - U[j]) <= tolerance
   ```

   This produces numerical approximations of `g_delta_star` and `u_delta_star`. The internal `U` vector is translated to satisfy `u[0]=0` only when constructing the output and checking its residual. The implementation does not use the later generic dual-solver loop.
7. `evaluate_sample()` records the error

   ```text
   error = max over states s of abs((1-gamma_n)*V_hat[s] - g_delta_star)
   ```

8. [summarize()](results.py) averages the error across trials with the same `(model,case_id,n)`. [plot_results()](results.py) plots these means, log-log fitted lines, and percentile-bootstrap 95% CIs computed from the raw trial errors.

`solver.dual_tol` controls the inner numerical bound gap for the specialized paths, while `solver.tolerance` controls the outer iteration. Floating-point padding is not a formal interval-arithmetic certificate, and neither setting alone certifies the statistical error of Algorithm 2.

The reported `residual` is the numerical inconsistency obtained by substituting the solution back into the Bellman operator. The average-reward solver also checks the increment span. An optimizer failure or failure of the outer iteration to converge is reported as an error.

The complete hard-instance experiment produces 7,200 empirical kernels across 1,800 trials, 14,400 model-result rows, and 480 aggregated points. The complete large-scale experiment produces 2,400 empirical kernels across 600 trials, 4,800 model-result rows, and 240 aggregated points. Each experiment produces eight square single-model plots.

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

New results use `schema_version=3` and `bellman_method=validated_specialized_bellman_operator`. The added `family_index` distinguishes the four independent kernels within a trial. They retain `average_residual` and `discounted_residual` and do not expose the internal optimization bounds as solution-error certificates. The true environment and population-truth cache can be reused when changing sampling seeds; all empirical values and errors are recomputed.

The two experiments use identical raw CSV columns. Use `case_id` to distinguish environments. For hard-instance, `case_id` is `p=0.2`, `p=0.5`, or `p=0.8`, and `hard_p` records the state-0 self-loop probability. `hard_p` is empty for Garnet, and `instance_seed` is empty for hard-instance. Complete state vectors are stored in NPZ rather than in two-state-specific columns such as `estimate_state0/1`:

```python
import numpy as np

with np.load("results/hard-instance/data/samples.npz") as samples:
    # These indices come from the corresponding raw_results.csv row.
    counts = samples["counts"][sample_index, family_index]       # (S,A,S)
    seed = samples["seed"][sample_index, family_index]
    scaled_value = samples["scaled_value"][sample_index, model_index]  # (S,)
```

`family_names` gives the family-axis order (`kl`, `fk`, `tv`, `wasserstein`), and `model_family_index` maps the eight models onto that axis. In older schema-2 files, `counts` and `seed` had no family axis because all models shared one empirical kernel.

Each `graph/` directory contains `sa_kl.png`, `sa_fk.png`, `sa_tv.png`, `sa_wasserstein.png`, `s_kl.png`, `s_fk.png`, `s_tv.png`, and `s_wasserstein.png` as 600-dpi PNG files. Every plotted point first takes the maximum error over states and then averages that error over repeated trials. The shaded band is the percentile-bootstrap 95% CI for that mean and is computed when plotting; it is not stored as extra columns in the CSV files.

Individual images and their plotting areas are square (3000 x 3000 pixels), with the full plot content centered on the canvas with tight outer margins. S-TV images currently omit both axis names; only large-scale `sa_tv.png` retains them. Text is 12-point except for the hard-instance legends and state/action/radius annotations, which use 14-point text. All images retain tick labels, have no top titles, and are saved separately for placement in the manuscript.

Fitted lines span the complete plotted sample-size range. The hard-instance slope still uses only points with `n >= 1000`, so the fitted segment below 1000 is an extrapolation and does not affect the slope. Each hard-instance plot contains three curves: green triangles for `p=0.2`, red squares for `p=0.5`, and blue circles for `p=0.8`, each with a matching-color fitted line and 95% CI. Its legend gives `p` and slope on three lines. Slopes are displayed to three decimal places; equal displayed slopes need not have equal fitted values. Large-scale plots keep black fitted lines and mean-error/slope legends. Neither experiment displays environment seeds.

The general solver currently evaluates the value-estimation component of Algorithm 2 and does not return a learned policy. The empirical slopes are intended for comparison with the theoretical rates in the manuscript.
