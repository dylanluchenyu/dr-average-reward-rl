# DR-AMDP 数值实验

## 运行

```bash
conda activate dr-amdp

python run.py --config configs/hard-instance.json
python run.py --config configs/large-scale.json

python run.py --config configs/hard-instance.json --smoke
python run.py --config configs/large-scale.json --smoke
```

默认执行完整实验并自动生成图；`--smoke` 使用临时目录。可用 `--workers 4` 指定并行进程数，或用 `--output results/my-run` 指定独立输出目录。

## 项目结构

```text
run.py                         唯一入口：读取配置、创建环境、构建模型、抽样和求解
environments.py               两种 nominal MDP 的生成函数
robust_bellman.py              八类鲁棒模型、SA/S Bellman 与通用求解器
sampling.py                    每个 (s,a) 独立抽 n 次，得到 P_hat
seeding.py                     为每个 case、n、trial 派生抽样 seed
results.py                     两组实验共用的 CSV、误差汇总、斜率和作图
configs/
  hard-instance.json           手工 2-state、2-action 环境的实验参数
  large-scale.json             随机 20-state、30-action 环境的实验参数
results/
  hard-instance/
    data/                     统一格式的数据
    graph/                    八张误差图
  large-scale/
    data/                     相同文件名、相同 CSV 列
    graph/                    相同命名与版式
```

两个实验都是同一个 `run.py` 读取不同配置。环境构造结束后，模型构建、经验核抽样、average/discounted 求解、误差汇总和作图使用同一套函数。

## 两份配置有什么区别

| 参数 | hard-instance | large-scale |
| --- | --- | --- |
| `environment.type` | `hard`：手工指定转移与奖励 | `garnet`：随机生成后固定 |
| 状态 / 动作数 | 2 / 2 | 20 / 30 |
| nominal MDP | `p_values = [0.1, 0.5, 0.9]`，共三份 | `instance_seeds = [20260828]`，共一份 |
| KL / $f_2$ 半径 | 固定为 0.01 | 按每份真实 P 的最小正概率计算 |
| TV / $W_2$ 半径 | 0.1 | 0.1 |
| 每个 (s,a) 的样本量 n | 20 个点：10 到 100000 | 30 个点：100 到 100000 |
| 每个 n 的重复次数 | 30 | 20 |
| 拟合斜率的点 | n ≥ 1000 | n ≥ 100，即全部点 |

`case` 表示一份固定 nominal MDP：hard 的三个 case 是三个 p；Garnet 的 case 由环境 seed 标识。增加 p 或环境 seed，就在每个 model 的图中增加一条曲线。

修改实验参数只需要改 JSON。复制配置后修改 `name` 可把结果保存为 `results/<name>/`；若改变了已有实验的环境参数，应使用新名称或新输出目录，以保留原来的固定环境。

## 环境如何构造

统一入口：[build_cases()](environments.py)。它为每个 case 返回形状为 `(S,A,S)` 的 `P` 与 `R`，供后面的同一个求解器使用。

**Hard 环境：[HardInstance.transition](environments.py) 与 [HardInstance.reward](environments.py)。**

对两个 action 都设置

$$
P(\cdot\mid0,a)=(1-p,p),\qquad P(\cdot\mid1,a)=(p,1-p),
$$

并令 $r(0,a,x)=1$、$r(1,a,x)=0$。两个 action 的真实转移行相同，但分别抽样，因此经验行一般不同。改变 p 可以观察不同转移结构下的误差收敛。

**Garnet 环境：[make_garnet()](environments.py)。**

每个 `(s,a)` 的转移行从 $\operatorname{Dirichlet}(1,\ldots,1)$ 抽取；每个 `(s,a)` 抽取 $\sigma\sim U(0,1)$；每个 `(s,a,x)` 的奖励先取 $\sigma(s,a)Z$，其中 $Z\sim N(0,1)$，再用整张奖励表的最小值和最大值统一缩放到 $[0,1]$。转移和奖励仅在创建 nominal MDP 时生成，此后的 trial 都从固定 P 抽样。

因此，两种环境的区别还包括 P、R 的生成规则；仅把 Garnet 的尺寸改为 2×2，得到的仍是小型随机 Garnet。

## 八个 model 如何构建和共用

[build_model_specs()](run.py) 为每个 nominal case 调用 [make_spec()](robust_bellman.py)，将 `SA/S × KL/f2/TV/W2` 组成八个配置。它们共享同一份 P、R；每次 trial 也共享同一份 P_hat。

| 论文 | 模型 | 对偶变量与数值解法 | 代码位置 |
| --- | --- | --- | --- |
| Lemma 1 | SA-KL | $\lambda$；标量优化 | `kl_sa_dual()` |
| Lemma 2 | S-KL | $(\phi,\lambda)$；联合约束优化 | `kl_s_dual()` |
| Lemma 3 | SA-$f_k$ | $\theta$；标量优化 | `fk_sa_dual()` |
| Lemma 4 | S-$f_k$ | $(\phi,\theta)$；联合约束优化 | `fk_s_dual()` |
| Lemma 5 | SA-TV | $\mu$；对偶线性规划 | `tv_sa_dual()` |
| Lemma 6 | S-TV | $(\phi,\mu)$；对偶线性规划 | `tv_s_dual()` |
| Lemma 7 | SA-Wasserstein | $\lambda$ 和辅助变量；对偶线性规划 | `wasserstein_sa_dual()` |
| Lemma 8 | S-Wasserstein | $(\phi,\lambda)$ 和辅助变量；对偶线性规划 | `wasserstein_s_dual()` |

这些函数都在 [robust_bellman.py](robust_bellman.py)，按论文第 3.4 节 Lemma 1--8 实现。

- SA-rec 的 `*_sa_dual()` 固定 $(s,a)$，返回该 action 的对偶最优值，由 Bellman 入口对 actions 取最大值。
- S-rec 的 `*_s_dual()` 固定 $s$，保留 $\phi\in\Delta(\mathcal A)$，返回该状态联合优化后的 Bellman value。

S-KL/TV 和 S-Wasserstein 使用共享预算，S-$f_k$ 使用对偶范数系数：

$$
\begin{aligned}
\text{S-KL/TV:}\quad & \lvert\mathcal A\rvert\,\delta,\\
\text{S-}f_k\text{:}\quad
& \lvert\mathcal A\rvert^{1/k}\bigl(1+k(k-1)\delta\bigr)^{1/k},\\
\text{S-Wasserstein:}\quad & \lvert\mathcal A\rvert\,\delta^\ell.
\end{aligned}
$$

KL/$f_k$ 限制在 nominal support；TV/Wasserstein 保留所有目标状态。

标量对偶使用 SciPy 的 bounded scalar optimization，S-KL/$f_k$ 使用带解析梯度的 SLSQP，TV/Wasserstein 使用 HiGHS 线性规划。

TV 用上下端点和 span 变量表示 Lemma 5/6 的跨度项。Wasserstein 用辅助变量 `transport_envelope[a,x]` 及以下约束表示 Lemma 7/8 的有限状态 inf：

$$
\texttt{transport\_envelope}[a,x]
\le \phi(a)z_{s,a}(y)+\lambda\rho(x,y)^\ell,
\qquad \forall a,x,y.
$$

这些是线性规划的代码辅助变量，不是论文的新符号，不占用 relative value 的 $u$。SA-TV/Wasserstein 对应这些 LP 的单 action 情形。当前 ground metric 为：

$$
\rho(x,y)=\texttt{ground\_distance}\,\mathbf{1}_{\{x\ne y\}}.
$$

Wasserstein 按自己的对偶式求解。$f_k$ 的搜索区间使用附录 Lemma 13 的紧集界；实验配置仍取 $k=2$。

统一入口为：

```python
robust_bellman_backup(V, P, r, gamma, spec, dual_tol)
```

它对应论文的 $\mathcal T_\gamma^*(V)$；`gamma=1` 时对应 $\mathcal T^*(V)$，只返回形状 `(S,)` 的数值向量。奖励数组必须由环境直接提供 `(S,A,S)`，不隐式广播。局部对偶目标做正仿射缩放以改善数值条件，再还原目标值；外层依然直接迭代完整 value。

代码中的数学符号与论文对应如下，配置和结果字段保留描述性名称：

| 论文符号 | 代码名称与含义 |
| --- | --- |
| $P$、$p_{s,a}(x)$ | 完整数组 `P` 与局部对偶函数的 `p`；经验核用同一接口传入 $\widehat P$。 |
| $r(s,a,x)$ | 求解器局部数组 `r`；环境与存储中的 `R` 是同一奖励数组。 |
| $V$、$z_{s,a}(x)$ | `V`、`z`，`z = r + gamma*V`；`z_normalized` 仅用于局部数值缩放。 |
| $\delta$ | 对偶函数参数 `delta`，对应配置 `radius`。 |
| $\phi$、$\lambda$、$\theta$、$\mu$ | `phi`、`lam`、`theta`、`mu`；`lambda` 是 Python 关键字。 |
| $k$、$k^*$ | `k`、`k_star = k/(k-1)`；`ModelSpec.f_k` 保存的是指数 $k$。 |
| $\ell$、$\rho(x,y)$ | `ell` 对应 `wasserstein_order`；`ground_distance` 是离散 ground metric 的非对角距离。 |
| $\lvert\mathcal S\rvert$、$\lvert\mathcal A\rvert$ | `num_states`、`num_actions`；索引 `s,a,x,y` 才表示状态或动作。 |
| $V_\gamma^*$、$(1-\gamma)V_\gamma^*$ | discounted 解的 `value`、`scaled_value` 字段。 |
| $g_\delta^*$、$u_\delta^*$ | average-reward 解的 `gain`、`bias` 字段，局部变量为 `g`、`u`。 |

$\mathcal T_\gamma^*$、$\mathcal T^*$ 始终表示鲁棒算子，不与论文的 nominal 算子 $T_\gamma^*$ 混用。优化向量使用 `dual_variables`，数组位置使用 `*_index` 或 `*_start`；数值容差 `tolerance`、`dual_tol` 不代指论文的统计误差 $\varepsilon$。

半径由配置选择：`radius` 直接给值；`radius_fraction_of_assumption_bound` 用于 KL/$f_2$。large-scale 使用比例 0.5，因此 SA-rec 的半径分别为：

$$
\begin{aligned}
\text{SA-KL:}\quad & -\frac{1}{2}\log(1-p_\wedge),\\
\text{SA-}f_2\text{:}\quad & \frac{p_\wedge}{4}.
\end{aligned}
$$

S-rec 再分别除以 $\lvert\mathcal A\rvert$。这取自论文基本 Assumption 的上界，不等于满足所有定理的更严格条件。

Lemma 1 的 $\lambda=0$ 必须按右极限解释：

$$
\lim_{\lambda\downarrow0}
\{-\lambda\delta-\lambda\log p_{s,a}[e^{-z_{s,a}/\lambda}]\}
=\min_{x:p_{s,a}(x)>0}z_{s,a}(x).
$$

因此代码不会将零直接代入指数；达到最小值的状态可以有多个，且只在 nominal support 上取最小值。这与 [Hu--Hong 的 KL 对偶推导及零点讨论](https://jeffhonglab.github.io/uploads/papers/preprints/report/HuHong2013_technicalreport.pdf) 一致（将其最大化 payoff 换为 $-z$）。$\delta=0$ 由入口直接返回 nominal backup；Lemma 1--8 本身陈述的是 $\delta>0$。

## 每次实验如何执行

统一调度在 [run_experiment()](run.py)，每份经验核的计算在 [evaluate_sample()](run.py)：

1. `build_cases()` / `load_cases()` 创建或读取固定 P、R；`build_model_specs()` 为每个 case 建立八个模型，半径不随 n 或 trial 改变。
2. `population_truth()` 调用 `solve_robust_average_reward(P, R, spec)`，为每个 (case, model) 计算真实核上的鲁棒平均收益 $g_\delta^*$，作为误差基准。
3. `sampling_seed()` 固定本次随机种子；`sample_kernel()` 对每个 (s,a) 抽 n 次，形成 $\widehat P=\mathrm{counts}/n$，总样本数是 $nSA$，不加平滑。
4. 令 $\gamma_n=1-n^{-1/2}$，八个模型分别调用同一个 `solve_robust_discounted_value(P_hat, R, gamma, spec)`。
5. 通用求解器反复调用 `robust_bellman_backup()`，按上述八个对偶式计算 operator 的最优值。即时奖励始终以 $r(s,a,x)+\gamma V(x)$ 进入同一个对偶目标；AMDP 使用 $\gamma=1$。
6. 求解器沿用 `DR_AMDP` 的直接迭代结构，迭代下标记为 $j$，避免与 $f_k$ 的指数 $k$ 混用。DMDP 从 $V_0=0$ 开始迭代 $V_{j+1}=\mathcal T_\gamma^*(V_j)$，以 $\lVert V_{j+1}-V_j\rVert_\infty$ 判停并返回 `scaled_value=(1-gamma)*V`；AMDP 从 $u_0=0$ 开始迭代 $u_{j+1}=\mathcal T^*(u_j)$，以 $\operatorname{Span}(u_{j+1}-u_j)$ 判停，得到 $g_\delta^*$、$u_\delta^*$ 的数值近似。AMDP 的迭代向量 `u_iterate` 只在输出时平移为 `u[0]=0`；代码不使用 reference-state 加速或松弛迭代。
7. `evaluate_sample()` 记录单次误差

   $$
   e=\max_s\left|(1-\gamma_n)\widehat V_{\gamma_n}^*(s)-g_\delta^*\right|.
   $$

8. [summarize()](results.py) 在相同 `(model,case_id,n)` 内平均各 trial 的 e；[plot_results()](results.py) 绘制这些均值和 log-log 拟合线，不计算 CI。

`solver.dual_tol` 控制内层优化器，`solver.tolerance` 控制外层迭代。标量求解器使用参数容差，SLSQP 使用目标/最优性停止容差，HiGHS 使用可行性和最优性容差（最低分别为 $10^{-10}$ 和 $10^{-12}$）。这些容差不是严格的 Bellman 误差证书。输出的 `residual` 是将结果代回数值 operator 后计算的不一致量；AMDP 还检查增量 span。优化失败或外层不收敛会报告失败。

hard-instance 正式产生 1800 份经验核、14400 行模型结果、480 个均值点；large-scale 正式产生 600 份经验核、4800 行模型结果、240 个均值点。两组都输出八张图。

## 输出在哪里，怎样读取

所有实验的 `results/<name>/data/` 使用同一套文件：

| 文件 | 用途 |
| --- | --- |
| `instance.npz` | 固定的真实 P、R；第一维为 case，即 `P[case_index,s,a,x]`。 |
| `truth.json` | 每个 case、model 在真实 P 上计算的 $g_\delta^*$。 |
| `samples.npz` | 每次抽样的完整 counts，以及每个 model 的完整 scaled value。 |
| `raw_results.csv` | 每个 (case,n,trial,model) 的半径、真值、状态最大误差与求解结果。 |
| `summary_results.csv` | 每个 (model,case,n) 的均值、样本标准差与斜率；作图的直接输入。 |
| `slope_results.csv` | 每条 (model,case) 曲线的 log-log OLS 斜率、截距和 $R^2$。 |

新结果使用 `schema_version=2`，保留 `average_residual` 和 `discounted_residual`，移除了旧的 `gain_lower/upper`、`oracle_gap`、`average_oracle_gap` 和 `error_numerical_bound`。现存结果不会自动重算；重新执行时，真值缓存会按 solver 源码哈希失效，并记录新的计算方法。

两组原始 CSV 的列完全相同。用 `case_id` 区分环境；`hard_p` 在 Garnet 中为空，`instance_seed` 在 hard 中为空。完整状态向量统一保存在 NPZ，不使用 `estimate_state0/1` 这类只适用于两状态的列：

```python
import numpy as np

with np.load("results/hard-instance/data/samples.npz") as samples:
    # sample_index、model_index 来自 raw_results.csv 对应行
    counts = samples["counts"][sample_index]                    # (S,A,S)
    scaled_value = samples["scaled_value"][sample_index, model_index]  # (S,)
```

`graph/` 中均为 `sa_kl.png`、`sa_fk.png`、`sa_tv.png`、`sa_wasserstein.png`、`s_kl.png`、`s_fk.png`、`s_tv.png`、`s_wasserstein.png`，统一为 600-dpi PNG。每个点先对状态取最大误差，再对重复实验取平均。

拟合直线覆盖全部样本量范围；hard-instance 仍只用 n ≥ 1000 的点拟合，n < 1000 的线段是外推，不改变斜率。hard 的直线与各 p 的点同色；large-scale 使用黑色拟合线，图例只显示均值点和 slope，不显示 seed。

目标论文为 *Distributionally Robust Average-Reward Reinforcement Learning: Finite-Sample Guarantees under Weak Communication*。当前实现评估 Algorithm 2 的值估计部分，通用 solver 尚未返回学习策略；图上的经验斜率用于与理论速率比较。
