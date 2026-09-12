# 八模型审计覆盖矩阵

状态词严格使用：**通过 / 发现问题 / 待验证**。  
共同采样状态：八模型对同一 `(case,n,trial)` 共享一份 `P_hat`，这是 paired design；sampling 已对全部 2,400 个 empirical kernels 精确重放通过。  
共同 large empirical 边界：4,800 条保存数据已全量对账；独立 operator 只对固定 `n={100,3562,100000}`、`replicate=0`、`sample_index={0,300,580}` 的八模型共 24 条重新检查最终 discounted 候选，不能说 4,800 条都被独立重解。

| model | 定义、support 与实际半径 | 独立 local oracle | population gain | bias | hard empirical discounted | large empirical discounted | 图/主张状态与测试路径 |
|---|---|---|---|---|---|---|---|
| `sa_kl` | `D_KL(q||p)`, `q<<p`；hard `delta=.01`；large `3.2748865e-6`；每 `(s,a)` 独立 budget | **通过**；direct q-primal 最大差 `6.126e-11`；zero-support/endpoint/scale/next-state reward 通过 | **通过**；hard 3 组解析；large gain `0.570352631129` 在 raw 独立区间内 | hard **通过**且唯一；large Bellman equation/归一化 **通过**，向量唯一性 **待验证** | **通过**；3 cases × 20 n × 30 trials 全量二状态参考 | **通过（分层）**；3 候选 raw residual 最大 `8.405e-10` | hard/large 数值图 **通过**；total slope 解释 **发现问题**。路径：`operator_validate.py::direct_primal_calibration`, `two_state_reference_audit.py`, `operator_large_scale_discounted_checks.csv` |
| `s_kl` | `D_KL(q||p)`, `q<<p`；shared `sum_a D<=A*delta`；hard `delta=.01`；large per-action parameter `1.0916288e-7` | **通过**；S-epigraph direct primal 最大差 `5.634e-11`；共享预算/随机控制器区分通过 | **通过**；hard 3 组解析；large `0.570356284299` 在 raw 独立区间内 | hard **通过**且唯一；large 方程/归一化 **通过**，唯一性 **待验证** | **通过**；不合并 independently sampled action rows | **通过（分层）**；3 候选 raw residual 最大 `7.193e-10` | `p=.1,.9` 不满足 Theorem 4 强半径；large 也不满足：**发现问题**（仅影响主张）。路径同上及 `operator_reference.py::direct_state_primal` |
| `sa_fk` | 当前仅 `f2=.5 sum (q-p)^2/p`, `q<<p`；hard `.01`；large `1.6374379e-6` | **通过**；direct quadratic primal 最大差 `4.648e-11`；active support/normalization 通过 | **通过**；hard 3 组解析；large `0.570451982349` 在 raw 独立区间内 | hard **通过**且唯一；large 方程/归一化 **通过**，唯一性 **待验证** | **通过**；全部 raw rows | **通过（分层）**；3 候选 raw residual 最大 `7.338e-10` | 只支持 `k=2`；large Theorem 4 强条件失败：**发现问题**（主张）。测试路径：`operator_reference.py` f2 primal/KKT、hard binary f2 reference |
| `s_fk` | 当前仅 f2；shared `sum_a D<=A*delta`；hard `.01`；large `5.4581264e-8` | **通过**；S-epigraph direct primal最大差 `9.131e-10`；不同 empirical rows/预算重分配/错误 deterministic controller 均覆盖 | **通过**；hard 3 组解析；large `0.570453691178` 在 raw 独立区间内 | hard **通过**且唯一；large 方程/归一化 **通过**，唯一性 **待验证** | **通过**；全部 raw rows | **通过（分层）**；3 候选 raw residual 最大 `9.423e-10` | hard extreme-p 和 large Theorem 4 强条件失败；不代表一般 k：**发现问题**（主张） |
| `sa_tv` | `TV=.5||q-p||_1`；可移入 nominal zero support；hard/large `delta=.1` | **通过**；mass-transfer LP 最大差 `1.110e-16`；off-support endpoint 通过 | **通过**；hard 3 组解析；large `0.524606307500` 在 raw 独立区间内 | hard **通过**且唯一；large 方程/归一化 **通过**，唯一性 **待验证** | **通过**；`p=.1` 得 `g*=0,Span=5` | **通过（分层）**；3 候选 raw residual 最大 `4.752e-10` | hard p=.1 有非 irreducible adversarial optimizer，但不是 Appendix F tightness：图数值 **通过**，hard/tight 称谓 **发现问题** |
| `s_tv` | TV；shared effective budget `A*delta`；hard/large `.1` | **通过**；S-epigraph LP 最大差 `1.708e-11`；共享 target/budget 通过 | **通过**；hard 3 组解析；large `0.485693505166` 在 raw 独立区间内 | hard **通过**且唯一；large 方程/归一化 **通过**，唯一性 **待验证** | **通过**；population SA=S 来自 action symmetry，不是一般等价 | **通过（分层）**；3 候选 raw residual 最大 `8.393e-10` | 不得把 hard population 相等扩张为 SA/S 一般等价：**发现问题**（主张） |
| `sa_wasserstein` | `W2`, `ell=2,d=1` equidistant；`W2^2=TV`；`delta=.1` => effective TV radius `.01` | **通过**；独立 transport LP 最大差 `5.551e-17`；W/TV routing 分别覆盖 | **通过**；hard 3 组解析；large `0.565543665203` 在 raw 独立区间内 | hard **通过**且唯一；large 方程/归一化 **通过**，唯一性 **待验证** | **通过**；`p=.1` 得 `g*=.45,Span=5` | **通过（分层）**；3 候选 raw residual 最大 `4.873e-10` | 一般 Wasserstein geometry 主张 **发现问题**；只支持 unit discrete metric。路径：`transport_identity_checks`, direct transport primal |
| `s_wasserstein` | 同上；shared effective budget `A*.01` | **通过**；S transport epigraph最大差 `2.123e-11`；W/TV S-routing 通过 | **通过（经验包络）**；hard 3 组解析；large saved gain 比 raw ref interval 上端高 `2.218e-11`，小于 local prod/ref 差 `3.016e-11`，在明确的 `2e-9` empirical envelope 内 | hard **通过**且唯一；large 方程/归一化 **通过**，唯一性 **待验证** | **通过**；全部 raw rows | **通过（分层）**；3 候选 raw residual 最大 `5.797e-10` | 一般 W geometry 主张 **发现问题**；raw interval 的微小跨界不得隐去。路径：`operator_truth_checks.csv`, transport LP |

## 共同结构性质覆盖

所有八模型均测试并通过：

- 使用 `R[s,a,x]+gamma*V[x]` 的 next-state-dependent reward 数据流；
- 零半径退化到 nominal expectation；
- 常量 payoff；
- state permutation 和 action permutation；
- `T_gamma(V+c1)=T_gamma(V)+gamma*c1`；
- 稀疏 empirical support；
- large-scale 极小 KL/f2 radius；
- 不同 action payoff offset/span 的原始尺度恢复。

## 证据文件

- 局部算子逐模型聚合：`operator_model_coverage.csv`
- 32 truths：`operator_truth_checks.csv`, `truth_numerical_report.md`
- 24 条 large 候选：`operator_large_scale_discounted_checks.csv`
- hard 全量：`hard_instance_row_differences.csv`, `hard_instance_audit_results.json`
- sampling/data 全量：`data_reconciliation_samples.csv`, `data_reconciliation_raw_rows.csv`
