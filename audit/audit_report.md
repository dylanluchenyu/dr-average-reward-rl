# DR-AMDP numerical experiments 独立审计报告

审计日期：2026-09-12（Asia/Hong_Kong）  
审计角色：ICLR 理论强化学习审稿、数值分析、实验复现审计  
实验仓库冻结版本：`82849dece9326a8c58af0e46c25e12bfaa278c57`（`main`，冻结时 tracked worktree clean）  
审计范围：Algorithm 2 的 value/gain estimation component；`f_k=f_2`；`W_2`、`ell=2`、`ground_distance=1`、离散等距离 metric；不审计 policy recovery。  
生产保护：未修改任何生产源码，未覆盖 `results/`，未正式重跑投稿实验。所有新增证据均在 `audit/`。

## 1. 总体结论

**数值实现和已保存数据整体通过；当前手稿的实验论证尚不具备直接投稿条件。**

已确认的正面结论是：保存的 2,400 个经验核、19,200 条 raw rows、720 个 summary points 和 32 条 slope 可被完整对账；八个 specialized Bellman 分支与独立原始优化问题一致；24 组 hard-instance truth 有二状态解析认证；8 组 large-scale truth 的 gain 与 Bellman 方程有独立 primal/dual witness 认证；hard 的 14,400 条 discounted scaled values 全量独立重算通过；large-scale 的预先固定 24 条分层候选通过独立最终点检查；sampling seed/counts 可逐样本精确重建。

审计没有发现要求重新采样或全面重跑 solver 的数值错误。投稿前必须处理的主要问题是：

1. 找到的候选手稿 PDF 第 11 物理页只有 `Numerical Experiments` 标题，没有正文、图或 caption；因而目前不存在可被逐句认证的实验主张。
2. 当前指标是 total error，不是纯 statistical error。无采样的 discount-to-average 项本身已有接近 `-1/2` 的 slope，并在许多大样本点占主导；现有 slope 不能单独“验证统计率”或高概率定理常数。
3. large-scale 的全部四个 divergence models 均不满足 Theorem 4 的更强 radius 条件，且其最大 `n=100000` 远低于 Theorem 2 对任何 `beta in (0,1)` 都需要的样本门槛下确界约 `2.464e7`。这些图只能作为定理前提之外的经验趋势，不能写成有限样本 theorem verification。
4. 当前 hard family 不是 Appendix F 的 tightness construction；当前 W2 只验证 unit equidistant metric 下到 TV 的精确归约；large-scale 只有一个固定 Garnet 环境。
5. 当前 provenance 足以由本次外部 freeze 认证，但生产 metadata 未记录 Git revision，truth cache key 未包含数值库版本，输出文件间也没有完整 hash lineage。

## 2. 状态总表

| 审计对象 | 状态 | 结论与证据边界 |
|---|---|---|
| 实际文件、函数、配置 | **通过（有结构差异）** | 所需入口均存在；`load_cases()` 实际定义在 `run.py:118`，不是预期说明中的 `environments.py`。行为无误，但文档结构应以源码为准。 |
| 冻结与当前/历史版本对应 | **通过（provenance 有缺口）** | 两个 metadata 中的六个生产源码 hash 与当前字节一致，配置一致；metadata 本身不含 commit，不能只凭 `dea267a` 或标签追溯历史 commit。 |
| 全量 NPZ/CSV 数据对账 | **通过** | 2,400 kernels、19,200 raw、720 summary、32 slopes；所有 exact/cardinality/index/count/RNG/metric checks 为 0 failures。 |
| 八模型 specialized local operator | **通过** | 24 个独立直接 primal、14 个 transport identity、16 个 endpoint/support/zero-radius、17 个结构性质均通过。direct primal 与 production 最大差 `9.131e-10`。 |
| hard population gain/bias | **通过** | 24/24 解析认证；最大 gain 差 `4.858e-10`，最大 unique normalized bias 向量差 `3.897e-9`。 |
| large-scale population gain | **通过** | 8/8 独立局部 oracle 检查；7 个保存 gain 落入 raw interval；`s_wasserstein` 高出 raw upper `2.218e-11`，小于该点 local production/reference 差 `3.016e-11`，并落入明确标注的 `2e-9` empirical envelope。 |
| large-scale bias | **通过（方程与归一化）/ 待验证（向量唯一性）** | 8/8 的 `bias[0]=0`、独立 Bellman equation、gain interval 通过；没有证明 normalized bias 唯一，因此不把向量距离当作 bias error bound。 |
| centered discounted solver | **通过** | 同次 iterate 取 `h,c`，恢复 `V` 与 scaled value 无 off-by-one；16 个专项 solver cases 通过。 |
| hard empirical discounted | **通过** | 14,400/14,400 二状态独立闭式/二分参考通过；最大 scaled-vector 差 `1.015e-9`。 |
| large empirical discounted | **通过（全量保存数据自洽）/ 通过（24 条分层独立候选）** | 4,800 raw 全量 data/metric 对账；`n={100,3562,100000}`、replicate 0、八模型共 24 条独立最终点 residual 全过。不能表述为 4,800 条均已独立重新求解。 |
| sampling/RNG | **通过** | 2,400/2,400 seeds/count tensors 可精确 replay；每行 `n` 次，零 support 未采出，无 smoothing/pseudocount/good-event resampling；八模型合法共享同一 `P_hat`。 |
| error/summary/slope 实现 | **通过** | 先 statewise max、再 trial mean；sample std 使用 `ddof=1`；OLS 无隐式 epsilon；最大 OLS 浮点差 `2.22e-16`。 |
| 理论条件与 slope 解释 | **发现问题** | 基本 Assumptions 通过，但部分/全部 divergence curves 不满足 Theorem 4；large n 不满足 Theorem 2 sample premise；total-error slope 被 discount bias 混杂。 |
| 手稿附件身份 | **待验证** | 请求中名为 `manuscript(1).pdf` 的字节文件未 materialize；审计使用唯一内容匹配的 41 页候选 PDF，SHA-256 已冻结。 |
| 候选手稿实验节 | **发现问题** | 冻结 PDF 第 11 物理页 Section 5 为空。冻结后 TeX source 并发加入了两状态定义，但仍没有图、caption、统计方法或 large-scale 附录；尚未编译进冻结 PDF。 |

## 3. 审计基准和冻结证据

### 3.1 实际项目结构

以下入口均存在并参与实际生产路径：

- `run.py`: `build_model_specs()`、`load_cases()`、`population_truth()`、`evaluate_sample()`、`run_experiment()`、`execute()`。
- `environments.py`: `HardInstance.transition`、`HardInstance.reward`、`make_garnet()`、`build_cases()`；这里没有 `load_cases()`。
- `robust_bellman.py`: `robust_bellman_operator()`、`solve_robust_discounted_value()`、`solve_robust_average_reward()`。
- `sampling.py`: `sample_kernel()`；`seeding.py`: `sampling_seed()`。
- `results.py`: `summarize()`、`plot_results()`。
- 两份正式 JSON、两份 result data 目录和 16 张 PNG 均存在。

八模型的保存轴不是字母序，而是：

```text
sa_kl, sa_fk, sa_tv, sa_wasserstein,
s_kl,  s_fk,  s_tv,  s_wasserstein
```

`ground_distance` 没有显式写在两份 JSON 中，但 `make_spec()` 默认值为 1，且正式 metadata 的完整 `ModelSpec` 已保存 `ground_distance=1.0`。这与本次规定范围一致；正文应显式披露，避免依赖代码默认值。

### 3.2 手稿证据边界

未找到名为 `manuscript(1).pdf` 的 materialized 附件。唯一标题、Algorithm、Assumptions、Theorems、Lemma 23 和 Appendix F 均匹配的候选是：

```text
/Users/luchenyu/Project/6a1ebbd8dca99195f7341ff3/manuscript/out/manuscript.pdf
SHA-256 6c1d783aab024b2dfa28e18ab98de12e1a1ae8f8f04a9ab645e97f25f6fd285d
41 pages; created 2026-09-09 14:49:14 HKT
```

候选手稿仓库冻结 HEAD 为 `f5d7334bfdd1d1ff02155612e4ae5e147288e709`，但工作树有修改且 `manuscript/out/` 未跟踪。因此本报告认证的是上面这个 PDF 的内容和 hash，不声称它与未出现的附件同字节，也不声称 PDF 必然由当前 dirty TeX source 编译。

在 freeze 之后，外部并发编辑把 `NumericalExperiments.tex` 从只有 section heading 更新为两状态 hard-family definition，并更新了 `References.tex`。三个审计子任务都确认没有写入手稿；本审计保留这些修改且没有合并到冻结证据。当前 source 仍没有实验图、caption、误差定义、拟合/CI 说明或 large-scale 附录。精确 drift hash 见 `post_freeze_drift.md`。

逐页核对的数学基准：第 2--7 物理页给出 next-state-dependent reward、同一 `q` 作用于 `R+gamma V`、SA/S operators 与 KL/f2/TV/W 定义；第 8 页为 Assumptions 1/2；第 9--10 页为 Algorithms 1/2 和 Theorems 2/3；第 11 页含 Theorem 4；第 35 页含 Lemma 23 gain sandwich；第 39 页为 Appendix F tightness construction。

### 3.3 可复现快照

- 运行时：Python 3.11.15、NumPy 1.26.4、SciPy 1.11.4、Matplotlib 3.8.4、pytest 8.3.5。
- `audit/freeze_manifest.json` 冻结 46 个生产/config/data/graph/manuscript 文件的 SHA-256、完整配置、runtime 和仓库状态。
- `audit/verify_freeze.py` 在冻结后、并发手稿编辑前检查为 46/46 通过。现在再次运行会正确报告 1 个 mismatch：仅 `NumericalExperiments.tex` 的 post-freeze 改动；实验仓库 HEAD 与全部 production/config/result hashes 仍保持冻结状态。该 drift 是 freeze 生效的证据，不是实验结果失败。
- 两个正式 metadata 记录 Python 3.11.15、NumPy 1.26.4、SciPy 1.11.4，且 source hashes 与冻结时当前源码逐项一致。

`run.py:146-164` 的 truth cache key 包含完整 `instance.npz` hash（覆盖保存的 P、R 和 case payload）、solver 设置、全部 per-case ModelSpec、半径/metric 和 `robust_bellman.py` hash。缺口是 Python/NumPy/SciPy 版本未参与 cache invalidation。`run.py:214-221` 记录依赖版本但不把它们放进 key；raw/summary/slope/PNG 也没有内嵌相互 hash lineage。

### 3.4 重跑安全

在数据全量对账通过后，分别运行了 hard 和 large 的隔离 smoke。`run.py:286-295` 证明 `--smoke` 忽略传入 output 并只在系统临时目录运行；两个 sentinel output 路径确实都未创建。正式非 smoke 路径会在成功后替换完整现有结果目录（`run.py:296-317`），所以本审计没有用默认完整命令探测。

## 4. 全量数据一致性

| experiment | cases | unique n | trials | kernels expected/actual | raw expected/actual | summary expected/actual | slopes expected/actual |
|---|---:|---:|---:|---:|---:|---:|---:|
| hard-instance | 3 | 20 | 30 | 1800/1800 | 14400/14400 | 480/480 | 24/24 |
| large-scale | 1 | 30 | 20 | 600/600 | 4800/4800 | 240/240 | 8/8 |

全量检查结果：

- `instance.npz` 的轴为 `(case,S,A,S)`；hard 为 `(3,2,2,2)`，large 为 `(1,20,30,20)`。P 非负、行和为 1；R 与 P 同形且位于 `[0,1]`。用环境 seed/p 重新生成与保存 instance 的最大差为 0。
- 按显式 `sample_index` 和保存的 `model_names` 轴连接 CSV/NPZ；没有依赖文件行顺序或模型字母序。每个 sample 恰有八个不同模型，无遗漏、重复或跨 case 错位。
- 2,400 份 counts 均为非负整数且每个 `(s,a)` 行和精确为 `n`；`counts/n` 与 empirical kernel 对应；nominal zero support 从未采出，也没有补回未观察到的正概率事件。
- 全部 raw `error` 精确等于 `max_s |scaled_value[s]-gain_saved|`；`truth`、`radius`、`n`、`total_samples`、`gamma=1-n^{-1/2}`、estimate min/max 和 residual 字段全部一致，最大差为 0。
- 绕过 `results.py` 重算 mean、sample std、trial 数和 OLS。mean/std 最大差 0；slope 最大差 `2.22e-16`、intercept `1.78e-15`、R2 `7.77e-16`。
- 所有 fitted means 均为正，无缺失值、零误差或隐式 epsilon。hard 拟合实际使用十个 `n>=1000` 点，首点为 1274；large 使用全部 30 个 `n>=100` 点。

这一步只证明保存数据内部和指标计算正确。truth 与 operator 的独立认证见下一节。

## 5. 八分支 Bellman operator 的独立认证

### 5.1 数学数据流

生产算子实际构造 `z[s,a,x]=R[s,a,x]+gamma*V[x]`（平移中心化后再恢复公共 offset，`robust_bellman.py:442-463`）。同一个 adversarial `q` 同时积分 reward 和 continuation value。独立测试使用真实 Garnet reward、稀疏 support 和显式 next-state-dependent/不同 action payoff；没有只依靠 hard 的 state-only reward。

生产路由与候选手稿一致：

- KL 是 `D_KL(q||p)`，并执行 `q << p`；独立测试覆盖零 nominal mass、重复最小 payoff、端点饱和、极小半径和不同 payoff scales。
- `fk` 固定为 `f2 = 0.5 sum_x (q_x-p_x)^2/p_x`，执行 support restriction；active-set 边界、常量 payoff 和归一化系数均覆盖。
- TV 是 `0.5 ||q-p||_1`，允许把质量移入 nominal zero support。
- SA 先在每个 action 上恢复原始 payoff 目标，再取 action max；S 使用共同原始 payoff target 和共享预算 `A*delta`，求的是 `min_joint max_a q_a[z_a]`，不是每 action 各一个 delta，也不是 deterministic controller shortcut。
- W2 分支先变换为 effective TV radius `(delta/d)^ell`；S 的共享 effective budget 是 `A*(delta/d)^ell`。

### 5.2 独立原始问题结果

`audit/operator_reference.py` 不导入生产 solver。它直接在 probability 或 transport variables 上建立：KL/f2 convex constraint、TV mass-transfer LP、W transport LP，以及 S-rec epigraph constraints。`audit/operator_validate.py` 只在最后把独立结果与 production output 比较。

| 证据组 | records | failures | 最大相关差/违反量 |
|---|---:|---:|---:|
| 八分支 × dense/sparse/unequal-scale direct primal | 24 | 0 | direct primal vs production `9.131e-10` |
| W transport identity/routing | 14 | 0 | 全部在预设容差内 |
| endpoint/support/zero-radius | 16 | 0 | 0 failures |
| constant/translation/permutation/scale/rare-radius properties | 17 | 0 | 0 failures |
| 两种 outer solver 专项 | 16 | 0 | 0 failures |
| 32 population truths | 32 | 0 | production vs reference local operator `4.300e-11` |
| large discounted stratified candidates | 24 | 0 | independent raw residual `9.423e-10`; scaled residual `8.393e-11` |

直接优化器返回 `success` 不是单独判据；每条还检查概率归一、非负性、budget、support、epigraph payoff 和可获得的 witness feasibility。全局最大 witness feasibility violation 为 `5.619e-13`。独立 oracle 的 `2e-8` envelope 是有 primal/dual/witness 支撑的数值包络，但仍不是解析浮点证明；报告不会把 production `dual_tol` 或 padding 冒充形式化 `epsilon_oracle`。

### 5.3 Wasserstein 归约

对多个随机 `p,q` 和 size `2,3,5`，独立 fixed-marginal transport LP 验证了

```text
W_ell(q,p)^ell = d^ell * TV(q,p)
```

当前 `delta=0.1, ell=2, d=1`，所以 SA effective TV radius 为 `0.01`；S shared effective budget 为 `A*0.01`。W2 与 TV 可以使用同一数值核心，但这不支持一般 ground metric，也不能把 W2 `delta=0.1` 与 TV `delta=0.1` 当成相同 ambiguity size。

## 6. Population truth、bias 与两种外层 solver

### 6.1 hard-instance 解析认证

保存实例与 `environments.py:26-39` 一致：

```text
P(.|0,a)=(1-p,p), P(.|1,a)=(p,1-p),
R(0,a,x)=1, R(1,a,x)=0.
```

令 adversarial cross probabilities 为 `a=Q(1|0)`、`b=Q(0|1)`。在本 24 个 population cells 全部满足 `a+b>0`，因此归一化 bias 唯一，且

```text
g*=b/(a+b), u*(0)=0, u*(1)=-1/(a+b), Span(u*)=1/(a+b).
```

独立 binary KL 二分、f2 闭式端点、TV 端点和 W2 effective-TV 端点验证 24/24 truth。指定检查点得到：`p=0.1, TV` 的 `g*=0, Span=5`；`p=0.1, W2` 的 `g*=0.45, Span=5`。最大保存/解析 gain 差 `4.858e-10`，最大 unique normalized bias 向量差 `3.897e-9`，Lemma 23 区间最大宽 `7.794e-10`。

### 6.2 large-scale truth

large 固定 Garnet 的 `p_min=6.54975163866514e-6`。八个保存 gains 为：

| model | saved gain | 独立判定 |
|---|---:|---|
| `sa_kl` | 0.570352631129 | gain 在 raw 独立 Lemma 23 区间内；通过 |
| `sa_fk` | 0.570451982349 | 同上；通过 |
| `sa_tv` | 0.524606307500 | 同上；通过 |
| `sa_wasserstein` | 0.565543665203 | 同上；通过 |
| `s_kl` | 0.570356284299 | 同上；通过 |
| `s_fk` | 0.570453691178 | 同上；通过 |
| `s_tv` | 0.485693505166 | 同上；通过 |
| `s_wasserstein` | 0.516713055462 | 比 raw upper 高 `2.218e-11`；在显式 empirical envelope 内；通过 |

八个独立 residual-at-saved-gain 最大 `2.103e-10`（large 子集）；仅 `s_wasserstein` 到 raw interval 的距离非零，为 `2.218e-11`。`bias[0]=0`、Bellman equation 和所保存 solution selection 全部通过；但本审计没有证明这个 20-state robust problem 的 normalized bias 唯一，所以没有把任意两个 bias vectors 的接近自动提升为向量误差界。

### 6.3 centered discounted solver

`robust_bellman.py:507-523` 在同一次 iteration 用 `bellman_h=T_gamma(h)` 和 `increment=bellman_h-h` 取 midpoint `c`，在更新 `h` 之前恢复

```text
V = h + c/(1-gamma) * 1,
scaled_value = (1-gamma)h + c*1.
```

这与平移等变性严格相容；没有观察到 off-by-one 或 offset recovery 错误。返回 residual 是完整 `||T_gamma(V)-V||_inf` 与 relative residual 的最大值。`h` 是 discounted relative value，不是 average-reward bias。

若未来获得严格 oracle bound `epsilon_oracle`，才可把 raw-value 误差写成 `(r_gamma+epsilon_oracle)/(1-gamma)`，scaled error 写成 `r_gamma+epsilon_oracle`。本次只报告独立 reference differences、witness 和 residual，不从 `dual_tol` 推导未经证明的误差界。

### 6.4 average-reward solver

`robust_bellman.py:538-550` 计算 `U_{j+1}=T(U_j)`，以最后 increment 的 span 判停；gain 取该 increment 的 midpoint；bias 使用已更新的 `U_{j+1}` 并归一化 `bias[0]=0`；最后重新计算 `||T(u)-u-g1||_inf`。32 组均 converged，未触发 max iterations。

hard 由唯一解析 bias 认证；large 的 gain 由独立 Lemma 23 interval 和局部 witness 认证。小 residual/窄 gain interval 不被误写为 large bias 向量唯一性证明。

### 6.5 truth 数值误差对曲线的影响

hard 全量将保存 gain/scaled value 换为独立 reference 后，单行 error 最大变化 `1.203e-9`；观察到的保守交叉检查量与每条曲线最小 trial error 的最大比值 `4.319e-7`，与最小 mean error 的最大比值 `3.579e-7`；重新拟合 slope 的最大变化 `7.03e-9`。因此 hard 当前数值误差不足以改变最小误差点、图上模型比较或 slope。

large 图上最小保存 mean error 约 `4.247e-5`（最小单 trial error `3.206e-5`），而分层候选的最大 independent scaled residual 为 `8.393e-11`；后者小约六个数量级。由于没有对 4,800 条 large rows 全部独立重新求解，本报告只据此判断“抽检未见足以改变曲线的数值误差”，不把它写成全量向量误差证书。

## 7. Sampling 与随机流

生产链路是 `sampling_seed(case,n,trial) -> sample_kernel(P,n) -> counts -> P_hat -> eight models`。源码与保存数据共同给出：

- `sampling.py:22-27` 为每个 task 新建 `default_rng(seed)`，然后对每个 `(s,a)` 顺序、独立调用 multinomial；没有 pseudocount、平滑、补 support 或 good-event 重采样。
- `run.py:168-204` 每个 sample 只抽一份 empirical kernel，随后八模型共享它；这是 paired design，不是八次独立 sampling。
- hard seed 由 `(base_seed,p_code,n,replicate)` 的 `SeedSequence` 派生；large seed 由稳定 SHA-256 key 派生。worker、执行顺序、output path 和 model order 不进入 seed。
- 2,400 个保存 seeds 均唯一且匹配独立派生；2,400 个完整 counts tensors 在 NumPy 1.26.4 下逐元素精确 replay，mismatch entries 为 0。
- hard 的相同 nominal action rows 并未被复制。仅 15/1,800 samples 的完整两-action count blocks 因离散随机性偶然相同，其余不同；这 15 个也逐元素等于顺序 multinomial replay。
- large 的 Dirichlet P 和随机 R 只在 instance 建立时生成一次；所有 600 sampling trials 都针对相同 `instance.npz`。`p_min` 只在构造固定 divergence radius 时来自 true P，没有用于修改 `P_hat`。

hard 的 Bernoulli 描述性检查也符合机制量级：三个 p 各汇总 31,235,760 draws，aggregate z-scores 为 `-1.950,-0.293,1.560`；`p=0.1,n=10` rare transition 的 120 行中零计数观察 49、期望 41.84，对称 rare complement 观察 40、期望 41.84。该统计检查是 sanity check；机制认证主要来自源码独立调用设计和 exact replay，而不是一次不显著性检验。

不同 `n` 使用不同 seed，不是 nested prefix samples。bootstrap 因而在每个 `(case,n)` 内按 trial 重采样，不同 n 独立重采样；同一 n 的八模型使用同一 resample index 以保持 pairing。

## 8. Error decomposition、理论条件与 slope

### 8.1 分解

审计计算：

```text
E_total    = ||(1-gamma_n) Vhat_gamma - g*1||_inf
E_stat     = (1-gamma_n) ||Vhat_gamma - V_gamma||_inf
E_discount = ||(1-gamma_n) V_gamma - g*1||_inf
```

全部 19,200 rows 都满足 `E_total <= E_stat + E_discount`，violations 为 0。`audit/no_sampling_controls.csv` 给出全部 case/model/n 的 `P_hat=P` 对照；hard 的对照另由完全独立解析程序覆盖，large 的全 n 对照是使用冻结 production solver 的诊断量，并明确不作为独立 oracle 证书。

no-sampling `E_discount` 的拟合 slope：hard 范围 `[-0.5024,-0.4795]`，large 范围 `[-0.5015,-0.4984]`。例如 large 在 `n=100000` 时，SA-KL 的 `E_discount` 约 `2.42e-4`，mean total error 约 `2.71e-4`；S-TV 的两者约 `4.21e-5` 与 `4.25e-5`。因此靠近 `-1/2` 的 total slope 至少部分、常常主要来自选择 `gamma_n=1-n^{-1/2}` 所引入的 deterministic discount bias。

### 8.2 Assumptions、Theorem 4 和样本门槛

所有 case/model 均满足其适用的基本 Assumption 1 或 2；nominal hard chains 和 strictly-positive Garnet kernel 均满足本次 nominal communication 前提。

Theorem 4 的更强 divergence radius 条件：

- hard：`p=0.1` 和 `p=0.9` 的 `s_kl,s_fk` 失败；其余 divergence cells 通过。
- large：`sa_kl,sa_fk,s_kl,s_fk` 全部失败。其半径设置对应基本 Assumption bound 的 0.5 fraction，不等于 Theorem 4 bound。

Theorem 2 的样本条件为

```text
n >= (16/p_min) log(2*S^2*A/beta).
```

配置没有 beta，所以主报告保留符号表达式。仅作 `beta=0.05` 示例：hard 的门槛是 p=0.1/0.9 时约 923、p=0.5 时约 185；实际 grid 分别从 1274、298 起满足。large 的表达式为 `(16/p_min)log(24000/beta)`；即便让 `beta -> 1`，下确界仍约 `24,638,025 > 100,000`，所以当前 large grid 没有任何点满足该前提。

不满足更强 Theorem 4 或 sample premise 不表示 Algorithm 2 的实现无意义，也不推翻已独立验证的数值结果；它限制的是论文可以援引的理论结论。

### 8.3 slopes 与 bootstrap

- hard 的 24 条 total slopes 在 `[-0.5074,-0.4689]`，R2 在约 `[0.9940,0.9996]`；5,000-draw paired bootstrap 中 16/24 个 95% slope intervals 包含精确 `-0.5`，`p=0.1` 的八条均不包含。
- large 的 8 条 total slopes在 `[-0.5484,-0.4832]`，R2 在约 `[0.9953,0.9985]`；8/8 的 95% intervals 均不包含精确 `-0.5`。这并不否认 `n^{-1/2}`-like 的有限区间趋势，但不支持“统计上确认 exponent 恰为 -1/2”。
- bootstrap 独立单位是同一固定 MDP、同一 n 下的 transition-sampling trial；它不含跨环境不确定性。
- 生产图只显示 mean 与 fitted line，无 confidence intervals。hard 的拟合域是 `n>=1000`，但 `results.py:114-117` 将虚线画到最小 `n=10`；这段是外推。

## 9. 现有图可支持的最强结论

### 9.1 hard-instance（适合正文，但需改名和限定）

八张 hard 图可以支持：在三个固定、对称二状态 nominal MDP 上，八个已实现 model 的 Algorithm 2 value component 的 mean total gain-estimation error 在 `n>=1000` 拟合域呈现约 `n^{-1/2}` 的经验下降，slope 位于 `[-0.507,-0.469]`；每个 trial 的八模型使用共同 empirical kernel。

它们不能支持：minimax lower bound、Appendix F tightness、纯 statistical rate、high-probability constants、policy suboptimality、SA/S 一般等价、一般 Wasserstein geometry，或“30 trials 是 30 个环境”。建议正文称为 `two-state diagnostic family`，不要仅因目录名而称 hard/tight instance。

逐模型的额外限制见 `model_coverage_matrix.md`，16 张图的逐图判断见 `figure_claim_matrix.md`。特别是 `p=0.1/TV` 的 adversarial optimizer 可非 irreducible，说明测试不只包含 irreducible optimizer；但这一个结构不能代表 weak communication 全部一般性或复杂 transient-state behavior。

### 9.2 large-scale（适合附录）

八张 large 图可以支持：在一个固定 `20-state,30-action` Garnet instance 上、条件于该环境的 20 次独立 transition-sampling trials 中，八个 model 的 total errors 都随 n 平滑下降；各曲线的保存数据、汇总和 24 条分层数值候选通过审计。

它们不能支持：跨随机环境 robustness、20 个独立 Garnet environments、Theorem 2 finite-sample premise、Theorem 4 divergence span bound、或把 SA/S divergence 曲线差异全部归因于 rectangularity。后者尤其因为 large 的 SA/S divergence radii 本身不同：

```text
SA-KL 3.2749e-6 vs S-KL 1.0916e-7,
SA-f2 1.6374e-6 vs S-f2 5.4581e-8.
```

### 9.3 建议的安全主张

> Across three fixed two-state MDPs and all eight implemented ambiguity-set/rectangularity combinations, the mean total error of the value component of Algorithm 2 decreases approximately as an n^{-1/2}-like trend over the fitted range n>=1000. The curves report ||(1-gamma_n)Vhat_gamma-g*1||_infinity and do not isolate transition-estimation error, because the population discount-to-average term induced by gamma_n=1-n^{-1/2} has a similar decay. Each trial uses one empirical kernel shared across all eight models.

W2 后应紧接限定：

> The Wasserstein experiments use ell=2 and the unit equidistant ground metric. Here W2(q,p)^2=TV(q,p), so delta=0.1 corresponds to an effective TV radius of 0.01; these experiments do not test general state-space geometry.

## 10. 投稿前最小行动

| 严重度 | 问题 | 受影响范围 | 最小修正 | 重算要求 |
|---|---|---|---|---|
| **高** | 冻结 PDF p.11 的实验节为空；post-freeze source 仅新增定义 | 手稿整体 | 完成 hard 正文和 large 附录，明确 model/radius/metric/sampling/error/fit；逐图 caption 限定证据；最终重编译后复核 | 不需 solver/采样 |
| **高** | total slope 被 discount bias 混杂 | 所有图和结论 | 把表述收缩为 total estimator 的 empirical trend；加入 audit 的 decomposition/CI 表或重绘 | 仅汇总/绘图 |
| **高** | hard 不是 Appendix F tight construction | hard 正文 | 改称 two-state diagnostic；与 Appendix F 分离 | 不需；若需要 tightness 则新增不同实验 |
| **高** | W2 特殊 metric 未在图内说明 | 两套 W2 图 | caption/正文写 `ell=2,d=1,effective TV radius=0.01` | 不需 |
| **高** | large 不满足 theorem sample premise，divergence 不满足 Theorem 4 | large 附录 | 只称 premise 外经验趋势；不得写 theorem/constant validation | 不需 |
| **中** | hard fit line 在 `n<1000` 外推 | 8 张 hard 图 | 只在 fitted domain 画线，或 caption 明示外推 | 仅重绘 |
| **中** | 图无 CI，模型比较是 paired | 16 张图 | 用 raw trials 加 CI；跨模型差异用 paired bootstrap | 仅汇总/绘图 |
| **中** | large 只有一个固定 Garnet | large 附录 | 写成 conditional-on-one-instance；若要跨环境结论再增加 seeds | 当前结论不需；扩展主张才需新环境/采样 |
| **中** | metadata/cache/lineage 缺口 | 后续正式产物 | 记录 commit+dirty state；cache key 纳入 runtime；metadata 加全部输出 hashes | 当前由 freeze 补足；未来正式 rerun 时改 |
| **低** | `load_cases()` 文档位置不符 | 开发文档 | 更新结构说明 | 不需 |

详细到页码、源码行、命令和受影响图的清单见 `pre_submission_minimal_fixes.md`。

## 11. 复现路径与证据等级

从仓库根目录、记录环境运行：

```bash
/opt/miniconda3/envs/dr-amdp/bin/python audit/verify_freeze.py --scope experiment
# strict all-scope check intentionally reports the documented post-freeze manuscript drift:
/opt/miniconda3/envs/dr-amdp/bin/python audit/verify_freeze.py --scope all
/opt/miniconda3/envs/dr-amdp/bin/python audit/data_reconciliation.py
/opt/miniconda3/envs/dr-amdp/bin/python audit/two_state_reference_audit.py
PYTHONPATH=. /opt/miniconda3/envs/dr-amdp/bin/python audit/operator_validate.py \
  --output audit/operator_validation_results.json
/opt/miniconda3/envs/dr-amdp/bin/python audit/theory_statistics.py \
  --bootstrap-draws 5000 --seed 20260912
```

补充、非独立证据：`pytest` 为 `1327 passed`；historical dual 比较脚本在其 `2e-8` threshold 下通过。README、`schema_version=2` 和 `bellman_method=validated_specialized_bellman_operator` 仅视为待核对说明，不作为证明。

主要证据文件：

- `freeze_manifest.json`, `verify_freeze.py`, `execution_log.md`, `post_freeze_drift.md`
- `data_reconciliation_report.md` 及全量 manifest/sample/raw/group/slope CSV
- `hard_instance_report.md`, `two_state_reference_audit.py`, `hard_instance_audit_results.json`, hard row/curve CSV
- `operator_validation_report.md`, `operator_reference.py`, `operator_validate.py`, `operator_validation_results.json`, truth/candidate CSV
- `truth_numerical_report.md`, `model_coverage_matrix.md`, `figure_claim_matrix.md`
- `theory_conditions.csv`, `no_sampling_controls.csv`, `error_decomposition.csv`, `bootstrap_mean_intervals.csv`, `bootstrap_slope_intervals.csv`, `theory_statistics_summary.json`

证据等级区分如下：hard population/discounted 为解析或独立二状态全量参考；local operators 为独立 primal/transport/witness 数值认证；large truth 为全量最终 Bellman/gain interval 认证；large empirical vectors 为全量保存数据对账加 24 条分层独立最终点检查；historical dual 和 repository tests 仅为补充。

## 12. 最终判决

若问题是“当前保存的 numerical results 是否由现有实现正确生成，八个实现分支是否在本范围内求解了候选手稿定义的问题”，答案是 **通过**，没有证据要求重新采样或全量重跑。

若问题是“当前候选 PDF 是否已经用这些图严谨支持了投稿主张”，答案是 **发现问题**：实验节为空，且未经限定的 `hard/tight`、一般 W2、纯 statistical `n^{-1/2}`、theorem verification、跨 Garnet 环境或 policy guarantee 主张都不受当前证据支持。

最小可投稿路径是：保留现有 raw/count/value/truth，使用 audit 的 decomposition 与 paired CI 重新汇总/重绘必要图，修正 fit-domain 显示，按上述限定写 hard 正文和 large 附录，并补 provenance。只有当作者希望主张 Appendix F tightness、一般 Wasserstein geometry 或跨环境泛化时，才需要设计并运行新的实验。
