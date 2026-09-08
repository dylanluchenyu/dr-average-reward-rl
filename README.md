# DR-AMDP 数值实验

本次在现有仓库上增补附录实验，没有重建项目。正文仍用 `hard-instance/`，
`Chen/`、所有旧配置、旧 CSV 和旧图都保留。没有删除、移动或重命名任何已有文件。
检查时仓库根目录没有 README，因此新增本文件；来源说明也只集中放在这里。

## 1. 怎么运行

在本仓库根目录打开终端（路径中有空格，要保留引号）：

```bash
cd "/Users/luchenyu/Project/Numerical Experiments"
conda activate dr-amdp
```

复用现有环境：Python 3.11、NumPy 1.26.4、SciPy 1.11.4、Matplotlib 3.8.4、pytest 8.3.5。
本次没有新建虚拟环境，也没有增加 CVXPY、Gurobi、PyYAML 等依赖。
如果在另一台机器上从零安装，使用已有的环境文件：

```bash
conda env create -f hard-instance/environment.yml
conda activate dr-amdp
```

已有 `dr-amdp` 时不用重复创建。无图形界面的终端可先 `export MPLBACKEND=Agg`。

先检查旧代码和新增求解器：

```bash
PYTHONPATH=hard-instance python -m pytest -q hard-instance/tests
```

然后先小后大（每次都新建结果目录，不覆盖上次）：

```bash
python large-scale/run.py --smoke
python large-scale/run.py
```

- `--smoke`：5 状态、3 动作，n = 100 / 1000 / 10000，每点 2 次，仅验证流程。
- 不带 `--smoke`：20 状态、30 动作，7 个 n，每点 20 次，SA-KL 和 SA-TV 各一张图。
- 每次成功后，终端打印本次 `output` 的完整路径。数据和 PDF/PNG 自动一起生成。
- 程序串行执行；同一次抽样由两个模型共享。n 大时使用 multinomial 计数，
  不需要真的存储上千万条 next-state 样本。

只重新画已有附录数据（将下方路径换成终端实际打印的目录）：

```bash
python large-scale/run.py --plot-only large-scale/results/formal_运行时间
```

重画会写入该 run 下新的 `replot_时间/`，不会覆盖旧图，也不会重新抽样或求真值。
新入口只支持这两个 SA 模型，不把 SA 的算法用于 S-rec。

## 2. 正文原命令保持不变

本次没有修改旧 `run_experiments.py`、统计主函数、配置和已有求解接口。
注意：**旧 runner 的默认输出目录原本就会覆盖旧 CSV，旧 plotting 也会覆盖旧 PNG。**
为遵守这次保留结果的要求，重跑时显式指定一个尚不存在的输出目录：

```bash
python hard-instance/run_experiments.py --config hard-instance/config_smoke.json --output large-scale/results/hard_check_my_run --workers 1
python hard-instance/plot_experiments.py --summary large-scale/results/hard_check_my_run/summary_results.csv --graph-dir large-scale/results/hard_check_my_run/graph
```

正式正文实验只需把配置换成 `hard-instance/config.json`，并换一个新的 output 目录。
原来的正文数据仍在 `hard-instance/data/hard_instance_8models/`，八张 PNG 仍在
`hard-instance/graph/`。没有新建 hard instance，也没有自动改正文参数。

需要诚实保留的两个限制：

- 原 hard instance 的奖励是 `R[0,a,x]=1, R[1,a,x]=0`，是论文一般奖励的合法特例，
  但它本身不检验对 next state 的非平凡依赖。新增 Garnet 的 R 确实随 x 改变。
- 原配置所有半径都是 0.1；在 p=0.1/0.9 时，S-KL 和 SA/S-f2 的半径不满足
  当前 manuscript Assumption 1 的充分条件。这**不意味着数值解一定不存在**，
  但这些旧曲线不能直接宣称是在该充分条件下验证定理。遵照保留参数的要求未修改。
  对称 hard instance 的 population SA/S gain 相同，不用于声称 rectangularity 性能差异。

本次工作期间另检测到 `config.json` 的中间 p 从 0.5 改为 0.3；这不是本次补充
代码所做的改动，已原样保留。旧正文 CSV/PNG 仍对应原来的 0.1/0.5/0.9，
不会自动随着配置修改而更新。当前 p=0.3 下的 S-f2 半径 0.1 也不满足
`delta < p_min/(A*k)=0.075` 这一充分条件。本次没有重跑或覆盖正文正式结果。

## 3. 附录到底做了什么

这里没有需要下载的外部数据集。`garnet.py` 用固定 `instance_seed=20260828`
生成一份已知真实转移 P 和已知奖励 R，整个正式实验都用这同一份环境。
随后模拟只能查询转移样本的学习者：

1. 对每个 `(state, action)` 从其真实 P 行独立抽 n 次，得到 `P_hat=counts/n`。
   没抽到的状态就是概率 0，不加 pseudocount，不抽取奖励。
2. 设置 `gamma = 1 - 1/sqrt(n)`；以 P_hat 为中心，半径维持不变。
3. 解经验 robust discounted Bellman 方程，得到 `V_hat`。
4. 将 V_hat 乘 `1-gamma`，作为每个起始状态的 average-gain 估计。
5. 与 **population P 下**的 robust average gain 比较。一次 trial 的误差为：

   ```python
   error = np.max(np.abs((1 - gamma) * V_hat - gain_true))
   ```

例如三个状态的误差是 `[0.02, 0.01, 0.03]`，本次 error 就是 0.03。
独立重复 20 次得到 20 个这样的 error，再取平均，才是图上的 **average error**。
也就是“先在状态中取最大值，再在 trials 中取平均”，不是把全部状态混着平均。

n 表示**每个 state-action pair** 的样本量；20×30 环境总量是 `600*n`。
相同 `(n,trial)` 下两模型共享一份经验核，不重复计算样本预算。
不同 n 的抽样独立，不使用嵌套样本。只有 transition sampling seed 随 trial 改变，
环境、奖励、radius 均不变。seed 通过原 `_stable_seed` 派生，不依赖任务完成顺序。

### 环境生成和半径

唯一正式环境方案是 dense Garnet 风格随机 MDP：

- `P[s,a,:] ~ Dirichlet(1,...,1)`：在概率单纯形上均匀。这是对 Wang 文中
  “uniform distribution”的明确具体化，不是已核实的原作者生成代码；不删小概率。
- `sigma[s,a] ~ Uniform(0,1)`，本项目明确把 sigma 解释为**标准差**。
  各 next state 的 `R_raw[s,a,x] ~ Normal(0,sigma[s,a])` 独立生成。
  从原文的 r(s,a) 扩展为 R(s,a,x)，是本论文需要的适配，不冒充原设置。
- 对固定环境的全部 `R_raw` 只做一次全局 min-max 归一化到 [0,1]。
  保存归一化后的 P、R、sigma、原始最小/最大值和 instance seed。
- TV 使用原实验习惯的 `delta=0.1`，定义为 `0.5 * ||q-p||_1`。
- KL 使用 `D_KL(q||p)`。先在固定 population 中求最小正概率 `p_min`，
  取 `delta=0.5*(-log(1-p_min))`，严格满足本文 SA-KL 的半径条件。
  正式默认实例 `p_min≈6.54975e-6`，`delta≈3.27489e-6`；smoke 环境不同，半径也不同。

KL 半径很小是论文充分条件的结果，不能为了显示更强鲁棒性而任意调大。
条件依赖 population 的 p_min；经验支持缺失只记录，不补齐。
本文非渐近高概率定理还要求足够大的 n；本次网格不声称满足其保守样本量门槛。
附录是**基于 Wang 等 Garnet 设置的扩展实验**，只检验此固定实例的估计误差趋势，
不是原论文完整复现，也不代表跨随机环境的平均表现。未增加 baseline 或额外实验。

### Bellman、真值与数值精度

每次 oracle 的完整输入是：

```python
z = R + gamma * V[None, None, :]
# SA: 每个 action 独立求 inf_q q·z，然后对 action 取 max。
```

这里 adversary 的同一个 q 同时影响立即奖励和下一状态价值。
不能预先计算 `sum(P*R)` 后当作固定奖励；独立测试专门检查这种错误。
多状态实现只支持 SA-KL/SA-TV；S-rec 的联合预算/随机策略计算仍保留在旧两状态实现，
没有被替换成逐 action 独立优化，也没有开发附录用的多状态 S-rec。

旧二状态闭式 solver 无法直接处理 20 状态，因此仅在原 `dr_rl_empirical.py`
末尾新增 general 函数：KL 用稳定的 exponential tilt/log-sum-exp dual 加可行 primal
夹逼；TV 用从大 payoff 向最小 payoff 转移质量的精确 half-L1 解。
KL 保持零支持，TV 允许向经验概率为零的状态移动质量，两者不能混淆。

population 真值使用 average Bellman 的 relative value iteration，0.5 松弛稳定迭代，
每次都检查：

```text
gain_lower = min(lower_T(h) - h)
gain_upper = max(upper_T(h) - h)
gain_true  = (gain_lower + gain_upper) / 2
```

lower_T/upper_T 已包含内部 oracle 的 primal/dual gap 与保守浮点 padding。
`average_residual` 是区间半宽，不是假装真值精确到零；这是一份数值证书，
不是有向舍入区间算术的形式化证明。不会用一个很大的 gamma 当作精确真值。
此 RVI **只计算离线 population 基准**，学习者仍只用 reduction to DR-DMDP，
不额外比较或实施另一套学习算法。

discounted solver 利用平移性质迭代相对值 h，再恢复公共常数，求的是同一 Bellman
方程。停止要求含 oracle 误差的 residual ≤ `1e-9`；oracle gap ≤ `1e-10`。
更严的 `1e-11` oracle 容差在本例小 KL 半径下低于保守浮点误差下限，故在正式
运行前由精度检查选定 `1e-10`，没有根据 slope 调参。

每个固定 population 模型的 gain/bias/区间缓存一次。缓存标识包括 P/R 文件、模型、
求解精度及求解源码 hash；改变数学设置会产生新缓存，不复用不匹配的真值。
原始 CSV 的 `error_numerical_bound = discounted_residual + 真值区间半宽`，
界定报告 error 相对精确 error 的数值误差量级。不能把它与抽样置信区间混淆。

## 4. 文件和函数怎么读

| 文件 | 用途和主要函数 |
|---|---|
| `large-scale/config.yaml`（新增） | 正式环境、n、trials、seed、半径规则、求解精度、smoke 尺寸。使用 JSON 语法这一合法 YAML 子集，仍由 json 读取。修改参数从这里开始。 |
| `large-scale/garnet.py`（新增） | `make_garnet` 只生成固定 P/R，不做学习、不算误差。旧 `Chen/model/large_scale.py` 使用全局随机数、指定 self-state 权重及 Bernoulli reward，不能直接表达这里的可复现方案，故保留它而新增这个小生成器。 |
| `large-scale/run.py`（新增） | `_instance` 加载/生成环境；`_models` 检查半径；`_truth` 求 population 基准并缓存；`run` 抽样、调用旧目录的求解器、保存数据；`_summarize` 调用原 bootstrap；`main` 解析命令行。不是第二套 oracle。 |
| `hard-instance/hard_instance.py`（最小修改） | 原 `HardInstance` 不变；仅把原 multinomial 循环提取为 `sample_kernel(P,n,seed)`，支持任意 S/A。原方法调用它，随机数顺序不变。 |
| `hard-instance/dr_rl_empirical.py`（补充） | 旧 `ModelSpec/make_spec/extreme_probability/solve_average/solve_discounted` 接口保留；末尾新增 `general_backup_bounds`、`solve_average_general`、`solve_discounted_general`，由附录直接 import。 |
| `hard-instance/statistics_helpers.py`（未改） | 直接复用 `_stable_seed` 和 `_mean_interval`；后者从 trial errors 有放回重采样，算均值的 95% percentile bootstrap CI。 |
| `hard-instance/run_experiments.py`（未改） | 正文原 runner；附录复用其 `_write_csv`、`_git_commit`。导入不会触发正文实验。 |
| `hard-instance/plot_experiments.py`（补充） | 旧 `make_figures` 和 CLI 不变；新增 `plot_large_scale`，复用 `_style/_read_csv`、颜色与小 marker。 |
| `hard-instance/tests/test_sampling.py`（补充） | 增加原随机数序列不变、通用计数与无平滑检查，旧测试保留。 |
| `hard-instance/tests/test_general_sa.py`（新增） | 独立 LP/约束凸优化对照、半径单调性、nominal 退化、transition reward、零支持、两状态等价、真值区间与 discounted residual 等检查。 |

没有把 oracle/solver 复制到 `large-scale/`，没有新增配置框架或辅助文档目录。

## 5. 数据、图和字段在哪里

```text
large-scale/results/
  cache/instance_*.npz          固定 population P、R、sigma、归一化信息、seed
  cache/truth_sa_*.json         population gain、bias、上下界、残差和模型设置
  smoke_时间/                  小规模端到端检查
  formal_时间/                 正式 20×30 实验
    sampled_kernels.npz        每个 (n,trial) 的 counts 与 n/replicate/seed
    gain_estimates.npz         按成功 raw CSV 行顺序保存每个状态的 scaled_value
    raw_results.csv           每次运行、每个模型一行
    summary_results.csv       每个 (model,n) 的均值和 95% CI
    metadata.json             实际配置、源码hash、依赖版本、Git commit、状态和缓存路径
    sa_kl.png / sa_kl.pdf      一张 SA-KL 图
    sa_tv.png / sa_tv.pdf      一张 SA-TV 图
```

metadata 中 `instance_file`、`truth_files` 相对于 `large-scale/results/`。
读取数组例如 `np.load(".../instance_....npz")["R"]`；读取 NPZ 不需要 pickle。
`gain_estimates.npz` 对应的是 `(1-gamma)*V_hat`，除以 `1-gamma` 即得到 V_hat。

raw CSV：`model/rectangularity/uncertainty/radius` 是模型；`n/total_samples` 分别
是每 pair/总样本量；`replicate/seed/instance_seed` 区分抽样与环境；`gain_true`
是 population gain 区间中点；`gain_lower/gain_upper` 是真值数值界；`error`
是该次 max-state error；`discounted_residual/average_residual/oracle_gap` 是
求解诊断；`empirical_zero_entries` 记录支持缺失；`status` 必须全部为 ok 才汇总。
summary 中 `mean_error` 为 trial 均值，`sample_std` 是 trial 间标准差，
`ci95_low/high` 是均值的点态置信区间，不是 95% trials 的取值范围。
失败不产生貌似成功的图；已有实际抽样与原始记录会保留，metadata 写明失败。

图使用原 hard-instance 的 serif 字体、小点、细误差棒、双 log 坐标，输出
600-dpi PNG 和嵌入字体的可编辑矢量 PDF。灰虚线固定是 `C*n^(-1/2)`，
C 由最后一个实测均值对齐，只用于比较方向和下降速率，**不是拟合线**。
实测点不连线、不删点、不强制改成 -1/2。20 次的 CI 只反映固定环境下的抽样
变化，2 次 smoke 的 CI 不能当正式统计证据。

若 error 的量级随 n 近似 n^(-1/2)，令 error≈epsilon，反解得到 n≈epsilon^(-2)。
这只能说与预测阶一致，不能写“实验证明了定理”。KL/TV 的半径不同，且只有一个
固定环境，也不把两张图解释为模型优劣比较。

## 6. 来源与许可核查（2026-09-08）

- 以提供的 `manuscript/manuscript.pdf` 的 transition-dependent reward、
  SA/S Bellman、Assumptions 1/2、Algorithms 1/2 为准；没有修改 manuscript。
- 正文来源：[Chen、Wang、Si，2505.10007](https://arxiv.org/abs/2505.10007)。
  已读其 `sections/05Experiments.tex` 和 `appendix/AdditionalExperiment.tex`。
  原 hard 图是单次独立估计加经验回归；本仓库原本已采用重复均值/CI，予以保留，
  没把这些统计设置冒充原文设置。其附录不是本次 Garnet 生成细节的依据。
- 附录来源：[Wang 等，2301.00858，Examples and Numerical Results](https://arxiv.org/html/2301.00858#S5)，
  同时核对 `camera_ready.tex`。原文同段写 G(20,40) 和 20 states/30 actions，
  采用后者。原文比较 gain-vs-iteration；本项目仍按自己的 reduction 画 error-vs-samples，
  不照搬其大半径或全部 baseline。
- 检查 arXiv、[AAAI 正式页面](https://ojs.aaai.org/index.php/AAAI/article/view/26775)
  与[第一作者主页](https://ywang294.github.io/)关联公开仓库后，**未找到能确认对应
  这篇 AAAI 2023 论文且许可可复用的实验源码**；不是断言作者没有发布。
- [average-reward-methods](https://github.com/abhisheknaik96/average-reward-methods)
  对应 Wan/Naik/Sutton 的非鲁棒 average-reward 研究，并非 Wang 2023。
- [robust-AMDP](https://github.com/Charliez7/robust-AMDP) 对应 ICML 2025 的
  *Provable Policy Gradient for Robust Average-Reward MDPs Beyond Rectangularity*。
  其 `garnet_mdp.py` 用稀疏 support 和归一化 Uniform 权重；`functions.py` 的
  L1 budget 需除以 2 才是本文 TV，且强制保留 nominal support，不适合直接作为
  本文 empirical TV oracle；还依赖 Gurobi。
- [fast-robust-mdps](https://github.com/wolframwi/fast-robust-mdps) 是相关鲁棒
  discounted MDP 的 C++ 实现，不是 Wang 2023 的实验代码。
- [2608.06545](https://arxiv.org/abs/2608.06545) 的作者是 Yuepeng Yang、**Yuxin Chen**、
  Yuejie Chi，不是 Zijun Chen；它是相关 SA-TV plug-in 理论来源，不能误归为梓君哥代码。

上述三个仓库在核查版本中均未找到明确 LICENSE，GitHub API 返回 license=null；
因此本次没有复制其源码，不擅自给它们添加许可证。检查版本依次为
`ecfef0a5325608ef312a629909cd8ae39796809b`、
`37ee11e97248ae87907f6fb7c4baa4baaf7db060`、
`e979c6441a137532965d0fda80ddb48feb5cadb7`。
新增代码为按论文数学定义的独立实现，保留仓库原有文件及其来源说明。

## 7. 本次运行记录

以下都是在实际仓库、conda `dr-amdp` 中执行所得，不是示例或合成作图数据：

| 已执行任务 | 实际目录与结果 |
|---|---|
| 附录 smoke | `large-scale/results/smoke_20260908T044245_384558Z/`；5×3，3 个 n×2 trials×2 models，共 12 行，完成并出图。 |
| smoke 重复性检查 | `large-scale/results/smoke_20260908T044347_917713Z/`；raw/summary CSV 与第一次逐字节相同，复用相同 population truth 缓存。 |
| **附录正式实验** | **`large-scale/results/formal_20260908T044313_621082Z/`**；20×30，7 个 n×20 trials×2 models，280 行全部 ok，14 个汇总点，完成并出图。 |
| 正文兼容性 smoke | `large-scale/results/hard_check_20260908_extension/`；192 行，四份 CSV 与修改前的同一 smoke 运行逐字节一致，旧绘图命令成功生成 8 PNG。 |

正式图可直接打开：

- SA-KL：[PNG](large-scale/results/formal_20260908T044313_621082Z/sa_kl.png) · [PDF](large-scale/results/formal_20260908T044313_621082Z/sa_kl.pdf)
- SA-TV：[PNG](large-scale/results/formal_20260908T044313_621082Z/sa_tv.png) · [PDF](large-scale/results/formal_20260908T044313_621082Z/sa_tv.pdf)
- [原始结果](large-scale/results/formal_20260908T044313_621082Z/raw_results.csv) · [汇总](large-scale/results/formal_20260908T044313_621082Z/summary_results.csv) · [完整 metadata](large-scale/results/formal_20260908T044313_621082Z/metadata.json)

真实观测：n 从 100 增至 100000 时，SA-KL 的平均误差从 0.0110789 降至
0.000270522，SA-TV 从 0.00879718 降至 0.000225876。全部 7 个点都保留；
没有为追求 -1/2 修改误差或拟合数据，图上只有明确标注的固定参考线。

检查结果：

- **73 项测试通过**（原 45 项 + 26 项通用 solver 测试 + 2 项抽样回归测试）。
  4 条 warning 来自独立测试 oracle 的 SLSQP 中间步越界裁剪，并非正式 solver 失败。
- 正式最大 discounted residual：`9.94142e-10`；最大 oracle gap：`9.99208e-11`；
  最大 average residual：`7.71000e-10`；最大 error 数值误差界：`1.76515e-9`。
- population SA-KL gain 中点 `0.5703526312246392`，区间
  `[0.5703526305109552, 0.5703526319383231]`；
  SA-TV gain 中点 `0.5246063077284991`，区间
  `[0.5246063069574997, 0.5246063084994986]`。
- 独立重放全部 140 份 multinomial counts，验证每行恰有 n 次、seed 正确；
  对全部 280 个估计重新检查完整 V 的 Bellman 方程，核算 error、均值及 bootstrap CI。
- 保存的源码 hash 与实际执行文件一致；旧正文数据、旧图和 Chen 文件 SHA256 未变。
  除上面说明的外部 p 配置变化外，本次只修改四个已有 Python 文件并新增所列文件。
- 两张正式 PNG 均为 3000×1800、600 dpi；PDF 字体全部嵌入为 TrueType。
  已打开实图检查小 marker、区间、轴标签和图例，没有遮挡或丢点。
- 正式 run 用时约 9.58 秒（仅本机记录，不作 runtime 实验），合计抽样预算
  `1,754,412,000` 条转移；保存的是其精确 multinomial 计数，而非十几亿行样本。

这次要求的 **SA-KL/SA-TV 正式附录实验已经执行**。其他六个模型的多状态附录
实验没有执行，也没有冒称支持；正文正式大网格仅保留旧结果，未重跑。
