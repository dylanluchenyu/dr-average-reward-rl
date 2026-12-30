# Distributionally Robust Average-Reward Reinforcement Learning: Finite-Sample Guarantees under Weak Communication

These experiments test whether the gain estimation error of Algorithm 1 decays as $n^{-1/2}$, where $n$ is the number of samples per state-action pair.

## Reproduce the experiments

Run from the repository root with Python 3.11.

```bash
python -m pip install -r requirements.txt
python run.py --config configs/hard-instance.json --output runs/hard-instance
python run.py --config configs/large-scale.json --output runs/large-scale
```

Each run saves eight PNGs in `runs/<experiment>/graph/` and the plotted means in `runs/<experiment>/data/summary_results.csv`. Add `--smoke` for a quick run in a temporary directory.

## Experiments

| Experiment | States × actions | Samples per pair | Trials per setting | Reference results |
| --- | --- | --- | --- | --- |
| [Hard instance](configs/hard-instance.json) (Section 5) | 3 × 2 | 20 sizes from 10 to 100,000 | 30 | [Plots](results/hard-instance/graph/) · [Slopes](results/hard-instance/data/slope_results.csv) |
| [Large scale](configs/large-scale.json) (Appendix G) | 20 × 30 | 30 sizes from 100 to 100,000 | 20 | [Plots](results/large-scale/graph/) · [Slopes](results/large-scale/data/slope_results.csv) |

- **Hard instance.** Each curve uses a different probability of staying in state 0 ($p=0.2,0.5,0.8$). Once the process leaves state 0, it cannot return. We adapt [Figure 2(b) of Wan et al.](https://arxiv.org/abs/2408.16262).
- **Large scale.** One fixed random MDP has four transient states and a closed core of 16 states. Within the core, 15 actions stay in the current group of eight states and 15 can reach the entire core.

Both experiments combine SA- and S-rectangular uncertainty with KL, $\chi^2$ (`fk` in filenames), total variation, and Wasserstein. The two rectangularity settings share samples within each family.

## Reading the plots

In each trial, [Algorithm 1](run.py) solves the empirical robust discounted MDP with $\gamma_n=1-n^{-1/2}$. Each marker averages the following error over trials, where $g_\delta^*$ is the robust optimal gain computed from the true kernel.

$$
\left\|(1-\gamma_n)\widehat v_{\gamma_n}^* - g_\delta^*\mathbf 1\right\|_\infty
$$

**Dashed lines** fit the robust mean error on log–log axes using $n\ge 1{,}000$ for the hard instance and all sample sizes for the large-scale experiment. The predicted slope is $-0.5$. Shading shows pointwise 95% bootstrap confidence intervals.

**The solid black line** appears only in the large-scale plots. The [non-robust baseline](robust_bellman.py) solves the same empirical MDP with $\delta=0$, using identical samples, rewards, and discount factor. We compare its scaled value $(1-\gamma_n)\widehat V_{\gamma_n}^*$ with the same robust gain $g_\delta^*$. Its error therefore approaches the gap $|g_0^*-g_\delta^*|$ between the nominal and robust gains.
