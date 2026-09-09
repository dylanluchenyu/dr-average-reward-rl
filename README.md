# DR-AMDP 数值实验

## 运行

```bash
conda activate dr-amdp

python run.py --config configs/hard-instance.json
python run.py --config configs/large-scale.json

python run.py --config configs/hard-instance.json --smoke
python run.py --config configs/large-scale.json --smoke

python run.py --config configs/hard-instance.json --plot-only
python run.py --config configs/large-scale.json --plot-only
```

默认执行完整实验并生成图；`--smoke` 使用临时目录；`--plot-only` 从已有汇总结果重画图。可用 `--workers 4` 指定并行进程数，或用 `--output results/my-run` 指定独立输出目录。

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

**Hard 环境：[HardInstance.transition](environments.py) 与 [HardInstance.state_reward](environments.py)。**

对两个 action 都设置

$$
P(\cdot\mid0,a)=(1-p,p),\qquad P(\cdot\mid1,a)=(p,1-p),
$$

并令 $R(0,a,x)=1$、$R(1,a,x)=0$。两个 action 的真实转移行相同，但分别抽样，因此经验行一般不同。改变 p 可以观察不同转移结构下的误差收敛。

**Garnet 环境：[make_garnet()](environments.py)。**

每个 `(s,a)` 的转移行从 $\operatorname{Dirichlet}(1,\ldots,1)$ 抽取；每个 `(s,a)` 抽取 $\sigma\sim U(0,1)$；每个 `(s,a,x)` 的奖励先取 $\sigma(s,a)Z$，其中 $Z\sim N(0,1)$，再用整张奖励表的最小值和最大值统一缩放到 $[0,1]$。转移和奖励仅在创建 nominal MDP 时生成，此后的 trial 都从固定 P 抽样。

因此，两种环境的区别还包括 P、R 的生成规则；仅把 Garnet 的尺寸改为 2×2，得到的仍是小型随机 Garnet。

## 八个 model 如何构建和共用

[build_model_specs()](run.py) 为每个 nominal case 调用 [make_spec()](robust_bellman.py)，将 `SA/S × KL/f2/TV/W2` 组成八个配置。它们共享同一份 P、R；每次 trial 也共享同一份 P_hat。

| 组成部分 | 数学含义 | 代码位置 |
| --- | --- | --- |
| `sa_*` | 每个 (s,a) 独立满足 $D(q_{s,a},p_{s,a})\leq\delta$ | `general_backup_bounds()` 的逐 action 分支 |
| `s_*` | 同一 state 内共享 $\sum_aD(q_{s,a},p_{s,a})\leq A\delta$ | `_s_row_bounds()` |
| `kl` | $D_{\rm KL}(q\|p)$，要求 $q\ll p$ | `_kl_row_bounds()`：指数倾斜和标量搜索 |
| `fk` | $D_{f_2}(q\|p)=\frac12\sum_x(q(x)-p(x))^2/p(x)$ | `_fk_row_bounds()`：截断 active-set 求解 |
| `tv` | $d_{\rm TV}(q,p)=\frac12\lVert q-p\rVert_1$ | `_tv_row_bounds()`：从高 payoff 状态向低 payoff 状态搬运质量 |
| `wasserstein` | 单位离散距离下 $W_2^2=d_{\rm TV}$ | `general_backup_bounds()` 将 radius² 转成 TV 预算 |

这些 Bellman 函数都在 [robust_bellman.py](robust_bellman.py)。S-rec 的 $W_2$ 总预算为 $A\delta^2$。S-rec 通过 [_projection()](robust_bellman.py) 计算各 action 达到共同 payoff 上限所需的最小成本，再在总预算内搜索该上限。

半径由配置选择：`radius` 直接给值；`radius_fraction_of_assumption_bound` 用于 KL/$f_2$。large-scale 使用比例 0.5，因此 SA-KL 为 $-\frac12\log(1-p_\wedge)$、SA-$f_2$ 为 $p_\wedge/4$，S-rec 再分别除以 A。这取自论文基本 Assumption 的上界，不等于满足所有定理的更严格条件。

## 每次实验如何执行

统一调度在 [run_experiment()](run.py)，每份经验核的计算在 [evaluate_sample()](run.py)：

1. `build_cases()` / `load_cases()` 创建或读取固定 P、R；`build_model_specs()` 为每个 case 建立八个模型，半径不随 n 或 trial 改变。
2. `population_truth()` 调用 `solve_average_general(P, R, spec)`，为每个 (case, model) 计算真实核上的鲁棒平均收益 $g_\delta^*$，作为误差基准。
3. `sampling_seed()` 固定本次随机种子；`sample_kernel()` 对每个 (s,a) 抽 n 次，形成 $\widehat P=\mathrm{counts}/n$，总样本数是 $nSA$，不加平滑。
4. 令 $\gamma_n=1-n^{-1/2}$，八个模型分别调用同一个 `solve_discounted_general(P_hat, R, gamma, spec)`。
5. 通用求解器反复调用 `general_backup_bounds()`。SA-rec 分 action 求最坏期望后取最大值；S-rec 求 action 之间共享预算的联合 minimax。即时奖励始终以 $R(s,a,x)+\gamma V(x)$ 进入对手的期望。
6. 求解器以相对 value h 迭代，收敛时由 $T_\gamma(h)\approx h+c\mathbf1$ 恢复 $V=h+c/(1-\gamma)$，并返回 `scaled_value=(1-gamma)*h+c`。
7. `evaluate_sample()` 记录单次误差
   $$
   e=\max_s\left|(1-\gamma_n)\widehat V_{\gamma_n}^*(s)-g_\delta^*\right|.
   $$
8. [summarize()](results.py) 在相同 `(model,case_id,n)` 内平均各 trial 的 e；[plot_results()](results.py) 绘制这些均值和 log-log 拟合线，不计算 CI。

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
