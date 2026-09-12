# Robust Bellman local oracle 与外层 solver 独立审计

## 结论

**当前投稿数据所用的八个 specialized robust Bellman 分支均通过本次独立数值审计；centered discounted 与 average-reward 外层 solver 的迭代、停止点、返回变量和 residual 定义也通过。**

本结论的证据边界如下：

- 24 个小规模原始 primal（3 类数据 × 8 模型）直接在 `q` 或 transport plan 变量上求解，全部通过；production 与原始 primal 的最大目标值差为 **9.131e-10**。
- 12 个固定边缘 Wasserstein transport LP 加 2 个 SA/S 分支路由检查全部通过；`W_ell^ell=d^ell TV` 的最大数值差为 **4.441e-16**。
- endpoint/support/zero-radius 共 16 项、结构性质与 next-state-dependent reward 共 17 项全部通过。
- 保存的 24 个 hard-instance truth 与 8 个 large-scale truth 全部在保存 bias 上用独立 oracle 重算；production 与独立局部值最大差 **4.300e-11**，独立增量区间最大宽度 **7.794e-10**，保存 gain 的独立 Bellman residual 最大 **4.858e-10**。
- large-scale 预先固定的 `n={100,3562,100000}`、`replicate=0`、`sample_index={0,300,580}`，每个 sample 覆盖八模型，共 24 个 discounted 候选，全部通过；独立 raw residual 最大 **9.423e-10**，换成 scaled-value 单位最大 **8.393e-11**。
- 本报告采用的独立参考误差容限为 **2e-9**。它由原始 primal 交叉校准和可行 witness 检查支持，但不是任意精度区间算术给出的形式化上界。

因此，在 operator/value/gain 层面没有发现需要重算当前 `results/` 的证据。bias 向量唯一性、所有 4,800 条 large-scale 历史 discounted 解的全量独立复算，以及论文 PDF 的逐页公式映射仍不应被声称已经由本分报告证明。

## 冻结证据

- Git revision: `82849dece9326a8c58af0e46c25e12bfaa278c57`
- Python 3.11.15, NumPy 1.26.4, SciPy 1.11.4
- `robust_bellman.py`: `dfc8732cfd0c1565da7b914f4f85e30d63831809bb93d6b88e83b7ef53c71b23`
- `docs/robust_bellman.md`: `081749041a9fe39b0eff7b531014e8631863aea2a5a9324e5d65053d645fa765`
- hard-instance `instance.npz`: `8e87cd38ac8c0147eeaa841652725dc6f6ce02ec9b0a5fa605985b229e220a4f`
- hard-instance `truth.json`: `9bc45f5c060d6395d6b2b1d4509d920d7be2647cd61b0a6fba6b70d197e9fbb8`
- large-scale `instance.npz`: `ad7d66caaf2aef8659f94986da6d5e73fde9d7e566a9ec6957a938f6ee4e3578`
- large-scale `truth.json`: `2b347d29de580b8e16d595e46c197f77c53582485467fd8c57dd26de705c6ba3`

保存结果中的 `robust_bellman.py` hash 与当前源码一致。本项只能证明代码身份；operator 正确性来自下面的独立复算，而不是 metadata 标签。

## 独立参考路径

`operator_reference.py` 不导入 `robust_bellman.py`。它包含两层互相校准的参考：

1. 小规模原始问题：KL/f2 用带 simplex、support、ambiguity budget 和 S-rec epigraph 约束的直接 SLSQP primal；TV 用 `(q,|q-p|,t)` LP；Wasserstein 用 `xi[a,x,y]` transport LP。最终接受的 24 个直接优化结果均由 SciPy 报告 success，并另行检查约束与目标值。
2. large-scale 路径：从原始 KKT 条件独立实现 KL/f2 payoff-target projection、TV 最小质量转移和 S-rec 共享 target 成本反演，并返回可直接检查的 adversarial `q`。其 witness 最大预算/概率/support 违反为 **5.619e-13**（32 truth）和 **5.182e-11**（24 个稀疏 empirical discounted 检查）。

S-rec 使用的约束是 `sum_a D(q_a,p_a) <= A*delta`，目标是 `min_q max_a q_a[z_a]`。共享预算随机化例得到 **0.45**；错误的 pure/deterministic-controller 值是 **0.40**，二者被明确区分。

## 八模型覆盖矩阵

下表的 “primal 差” 是 production 对直接原始 `q`/transport primal 的最大差；truth 指标覆盖该模型的所有保存 population truth；discounted residual 来自三层 large-scale 抽检。

| 模型 | 原始 primal 最大差 | truth 局部值最大差 | truth gain 区间最大宽度 | truth 保存 gain 最大 residual | large-scale raw / scaled residual 最大值 | 状态 |
|---|---:|---:|---:|---:|---:|---|
| sa_kl | 6.126e-11 | 4.300e-11 | 6.542e-10 | 3.755e-10 | 8.405e-10 / 7.373e-11 | 通过 |
| s_kl | 5.634e-11 | 3.922e-11 | 6.665e-10 | 3.623e-10 | 7.193e-10 / 7.193e-11 | 通过 |
| sa_fk | 4.648e-11 | 5.485e-14 | 7.771e-10 | 4.297e-10 | 7.338e-10 / 7.338e-11 | 通过 |
| s_fk | 9.131e-10 | 2.246e-11 | 7.794e-10 | 4.298e-10 | 9.423e-10 / 7.262e-11 | 通过 |
| sa_tv | 1.110e-16 | 4.818e-14 | 7.771e-10 | 4.857e-10 | 4.752e-10 / 4.032e-11 | 通过 |
| s_tv | 1.708e-11 | 3.061e-11 | 7.773e-10 | 4.858e-10 | 8.393e-10 / 8.393e-11 | 通过 |
| sa_wasserstein | 5.551e-17 | 5.451e-14 | 7.771e-10 | 3.982e-10 | 4.873e-10 / 4.873e-11 | 通过 |
| s_wasserstein | 2.123e-11 | 3.016e-11 | 7.771e-10 | 3.983e-10 | 5.797e-10 / 1.522e-11 | 通过 |

注意：这里 `fk` 只认证 `f2`，Wasserstein 只认证保存配置的离散等距离 metric。不能据此扩张到一般 `k` 或一般 ground geometry。

## Large-scale 八组 population truth

区间列是保存 normalized bias `u` 上的 `[min_s(T_ref(u)-u), max_s(T_ref(u)-u)]`。因为 `T_ref` 仍是浮点参考，判定时将上下端各扩张经验参考容限 `2e-9`；原始区间仍完整列出，避免把经验容限伪装成形式化证书。

| 模型 | 保存 gain | 独立原始增量区间 | 宽度 | 保存 gain residual | production/ref 局部值差 | witness 违反 | 状态 |
|---|---:|---:|---:|---:|---:|---:|---|
| sa_kl | 0.570352631128951 | [0.570352631069736, 0.570352631170641] | 1.009e-10 | 5.921e-11 | 1.924e-11 | 3.835e-15 | 通过 |
| s_kl | 0.570356284298736 | [0.570356284252560, 0.570356284497635] | 2.451e-10 | 1.989e-10 | 2.178e-11 | 1.798e-15 | 通过 |
| sa_fk | 0.570451982349498 | [0.570451982299962, 0.570451982397263] | 9.730e-11 | 4.954e-11 | 5.485e-14 | 3.341e-15 | 通过 |
| s_fk | 0.570453691177505 | [0.570453691152703, 0.570453691387805] | 2.351e-10 | 2.103e-10 | 2.246e-11 | 8.142e-15 | 通过 |
| sa_tv | 0.524606307500004 | [0.524606307492931, 0.524606307704501] | 2.116e-10 | 2.045e-10 | 4.818e-14 | 5.619e-13 | 通过 |
| s_tv | 0.485693505165636 | [0.485693505088581, 0.485693505169670] | 8.109e-11 | 7.706e-11 | 3.061e-11 | 1.776e-15 | 通过 |
| sa_wasserstein | 0.565543665202551 | [0.565543665171935, 0.565543665328104] | 1.562e-10 | 1.256e-10 | 5.451e-14 | 4.729e-13 | 通过 |
| s_wasserstein | 0.516713055461738 | [0.516713055399542, 0.516713055439558] | 4.002e-11 | 6.220e-11 | 3.016e-11 | 3.258e-13 | 通过 |

最后一行的保存 gain 比未扩张上端高 `2.218e-11`，小于同一点 production/ref 局部差 `3.016e-11`，并包含在明确标注的经验扩张区间内。这不是数学矛盾，也不能被隐去为“精确包含”。

## Centered discounted solver

源码在 `robust_bellman.py:494-523` 实际执行：

```text
y = T_gamma(h)
d = y-h
c = (min(d)+max(d))/2
V = h + c/(1-gamma) * 1
scaled_value = (1-gamma)h + c*1
```

`h`、`y` 和 `c` 来自同一次迭代；候选值在更新 `h <- y-y[0]` 之前形成。八模型逐迭代重放得到：返回 `value` 差 **0**、返回 `scaled_value` 差 **0**、平移恢复恒等式最大误差 **5.551e-16**，没有 off-by-one 或 offset 恢复错误。

在独立 direct contraction 小 MDP 上：

- production/reference raw value 最大差 `2.230e-9`；
- scaled value 最大差 `3.791e-10`；
- production 候选在独立 operator 下 raw Bellman residual 最大 `9.889e-10`。

保存的 large-scale 分层候选如下：

| n | sample_index | replicate | 八模型最大 raw residual | 最大 scaled residual | 最大 production/ref 局部差 | 最大 witness 违反 | 最大 `|V|` | payoff span 最大值 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0 | 0 | 8.393e-10 | 8.393e-11 | 3.046e-11 | 5.182e-11 | 5.818 | 1.041 |
| 3562 | 300 | 0 | 9.423e-10 | 1.579e-11 | 3.772e-11 | 2.082e-12 | 34.094 | 1.047 |
| 100000 | 580 | 0 | 7.645e-10 | 2.418e-12 | 2.262e-11 | 6.817e-13 | 180.479 | 1.048 |

保存 residual 与独立 residual 的最大差为 **1.560e-11**。这覆盖实际高折扣 value 尺度；`T(V+c1)=T(V)+gamma*c1` 在结构测试的 `c=100` 下误差为 **1.421e-14**。

若只能把独立 oracle 精度视为经验校准，不能把 `dual_tol` 或本报告的 `2e-9` 直接写成严格的 `epsilon_oracle`。形式上仍应区分 raw-value 误差界除以 `1-gamma` 与 scaled-value 误差界；当前实验报告的是后者。

## Average-reward solver

源码在 `robust_bellman.py:526-551` 实际使用 `U_{j+1}=T(U_j)`，从同一步 `increment=U_{j+1}-U_j` 的 min/max 中点取 gain，并返回 **`U_{j+1}`** 归一化后的 bias。八模型逐迭代重放得到保存 gain 最大差 `4.441e-16`、bias 最大差 `3.553e-15`，返回定义与文档一致。

独立 normalized relative-value iteration 的八模型小 MDP 结果：

- gain 最大差 `2.117e-10`；
- normalized bias 最大差 `5.935e-10`；
- 两个初始化的 gain 最大差 `3.758e-12`；
- 两个初始化的 normalized bias 最大差 `3.654e-11`；
- 保存候选的独立 gain 区间最大宽度 `4.685e-10`，独立 residual 最大 `3.239e-10`。

生产 solver 对 raw `U_j` 不逐步中心化。实际保存 truth 的重放显示 hard-instance 最多 94 次迭代、raw iterate 最大绝对值 **46.759**；large-scale 最多 16 次迭代、最大绝对值 **9.205**。在当前数据尺度没有观察到公共 offset 导致的消减问题，但这不是任意长迭代的稳定性证明。

全部 32 个 truth 都通过 Bellman equation、gain 区间、`bias[0]=0` 与返回重放。**bias 向量差只作为数值诊断；未证明各实例 normalized bias 唯一，因此不把 gain 通过写成 bias 唯一性通过。**

## 关键定义与数值性质

- 数据流：独立参考始终构造 `z[s,a,x]=R[s,a,x]+gamma*V[x]`。八分支 next-state-dependent reward 检查均与 production 一致，并与错误的 nominal-frozen reward 路径至少相差 `1e-3`。
- KL：直接使用 `D_KL(q||p)`，`p=0` 位置禁止 `q>0`；并列最小值、endpoint 和 sparse support 通过。
- f2：直接使用 `0.5*sum((q-p)^2/p)`；active support、endpoint 和 sparse support 通过。
- TV：直接使用 `0.5||q-p||_1`，允许向 nominal support 外搬运质量；endpoint 检查确实把质量移入 `p=0` 的最低 payoff 状态。
- Wasserstein：transport LP 独立验证 `W_ell(q,p)^ell=d^ell TV(q,p)`；当前 `delta=.1, ell=2, d=1` 的有效 TV radius 是 **0.01**。SA 与 S 分支分别经 transport primal 验证，不能仅以复用 TV 数值核心代替路由证据。
- S-rec：独立 epigraph primal 使用共享 `A*delta`；不按 action 分别给 `delta`，也不按 `phi` 加权 ambiguity cost。
- 数值性质：零半径、常量 payoff、正比例缩放、state/action 同时重排和平移等变均通过。结构测试的最大 production/reference 差 `4.242e-11`，正比例缩放误差 `2.845e-10`，重排误差 `2.220e-15`。

## 未通过与待验证项

### 未通过

本分报告在预先声明的容限和当前数据尺度内 **0 项未通过**。

### 待验证 / 不应过度声称

1. **形式化 oracle 误差证书**：`2e-9` 是由直接 primal、独立 KKT 路径、可行 witness 和多路径一致性得到的经验容限，不是区间算术或完整 primal-dual 严格界。
2. **bias 唯一性**：已验证 Bellman equation、gain、归一化和多初始化接近；没有从这些现象推出 normalized bias 唯一。
3. **large-scale 历史 discounted 全量复算**：本分报告只独立重算固定清单 `sample_index 0/300/580 × 8 models`。这支持外层 solver 与实际尺度，但不等于 4,800 行全部独立重新求解。
4. **一般 Wasserstein geometry / 一般 f_k**：均不在当前实现范围内，不得由这些实验外推。
5. **论文逐页一致性**：当前工作区与本次附件目录未提供可读取的 `manuscript(1).pdf` 文件；本分报告依据用户请求中明确给出的数学定义及 `docs/robust_bellman.md` 做实现审计。最终主报告若能访问论文 PDF，仍需补公式/页码映射。

## 复现

```bash
PYTHONPATH=. /opt/miniconda3/envs/dr-amdp/bin/python \
  audit/operator_validate.py --output audit/operator_validation_results.json

/opt/miniconda3/envs/dr-amdp/bin/python -m pytest -q \
  tests/test_general_sa.py tests/test_operator_comparison.py tests/test_operators.py
```

本次独立程序运行汇总为 143 个结构化检查全部通过；仓库既有针对性测试为 **1312 passed**（31 个 SLSQP 边界裁剪 warning，无失败）。

输出：

- `audit/operator_reference.py`：独立原始 primal 与 scalable reference oracle。
- `audit/operator_validate.py`：可执行审计入口。
- `audit/operator_validation_results.json`：完整逐检查结构化结果。
- `audit/operator_truth_checks.csv`：全部 32 truth 的逐项 gain 区间、residual 与 witness。
- `audit/operator_large_scale_discounted_checks.csv`：large-scale 分层抽检 24 条记录。
- `audit/operator_model_coverage.csv`：八模型聚合覆盖矩阵。
