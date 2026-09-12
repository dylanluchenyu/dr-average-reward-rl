# Population truth 与数值误差报告

本报告逐项覆盖正式配置的 24 个 hard-instance truths 和 8 个 large-scale truths。`gain`、`bias` 和 discounted scaled value 分开判断；gain 通过不自动代表 bias 向量唯一。

## 1. 判定标准与证据等级

### Hard-instance

主参考是完全独立的二状态数学程序 `two_state_reference_audit.py`：binary KL 用 180 次二分，f2/TV/W2 使用原始定义的端点，S-rec 使用 shared-budget threshold；不导入生产 operator 或仓库既有 reference test。因为全部 population cells 满足 `a+b>0`，`u(0)=0` 下的 bias 唯一，可直接比较向量。

预先声明阈值：gain `5e-9`、bias `1e-8`、empirical scaled value `5e-9`。同时报告实际差、独立 Bellman residual 和 Lemma 23 width，不把阈值本身当作正确性证明。

### Large-scale

主参考是 `operator_reference.py` 的独立 KKT/projection/mass-transfer oracle。对保存 normalized bias `u`，计算 `T_ref(u)-u` 的 statewise min/max，形成 Lemma 23 raw interval，并检查 adversarial `q` 的 probability/support/budget/epigraph feasibility。

参考 oracle 的 empirical tolerance 为 `2e-9`，由 direct q/transport primals、independent scalable path 和可行 witness 校准；它不是 interval arithmetic 给出的形式化误差界。下表保留 raw interval。只有 `s_wasserstein` 保存 gain 比 raw upper 高 `2.218e-11`；该差小于同一点 production/reference local difference `3.016e-11`，且在显式 `2e-9` 扩张 envelope 内。因此判为“通过（经验包络）”，不谎称 raw interval 精确包含。

## 2. Hard-instance 24 组解析 truth

所有行 `bias[0]=0`。`bias diff` 是保存 bias 与唯一解析 normalized bias 的 `l_inf` 差；`ind residual` 是保存 `(u,g)` 经独立二状态 operator 的 Bellman residual。

| case | model | saved g | analytic g | abs diff | bias diff | ind residual | Lemma width |
|---|---|---:|---:|---:|---:|---:|---:|
| p=0.1 | `sa_kl` | 0.294170038366 | 0.294170038175 | 1.910e-10 | 3.054e-09 | 3.755e-10 | 6.271e-10 |
| p=0.1 | `sa_fk` | 0.287867965850 | 0.287867965644 | 2.061e-10 | 3.885e-09 | 4.297e-10 | 7.771e-10 |
| p=0.1 | `sa_tv` | 4.856670621e-10 | 0 | 4.857e-10 | 3.885e-09 | 4.857e-10 | 7.771e-10 |
| p=0.1 | `sa_wasserstein` | 0.450000000049 | 0.45 | 4.856e-11 | 3.885e-09 | 3.982e-10 | 7.771e-10 |
| p=0.1 | `s_kl` | 0.294170038347 | 0.294170038175 | 1.718e-10 | 3.153e-09 | 3.623e-10 | 6.474e-10 |
| p=0.1 | `s_fk` | 0.287867965849 | 0.287867965644 | 2.051e-10 | 3.897e-09 | 4.294e-10 | 7.794e-10 |
| p=0.1 | `s_tv` | 4.857847458e-10 | 0 | 4.858e-10 | 3.886e-09 | 4.858e-10 | 7.773e-10 |
| p=0.1 | `s_wasserstein` | 0.450000000048 | 0.45 | 4.841e-11 | 3.885e-09 | 3.981e-10 | 7.770e-10 |
| p=0.5 | `sa_kl` | 0.429407429733 | 0.429407429727 | 6.539e-12 | 0 | 6.539e-12 | 1.110e-16 |
| p=0.5 | `sa_fk` | 0.429289321881 | 0.429289321881 | 5.551e-17 | 0 | 5.551e-17 | 0 |
| p=0.5 | `sa_tv` | 0.4 | 0.4 | 5.551e-17 | 1.110e-16 | 1.665e-16 | 1.110e-16 |
| p=0.5 | `sa_wasserstein` | 0.49 | 0.49 | 0 | 0 | 0 | 0 |
| p=0.5 | `s_kl` | 0.429407429766 | 0.429407429727 | 3.922e-11 | 1.110e-16 | 3.922e-11 | 0 |
| p=0.5 | `s_fk` | 0.429289321874 | 0.429289321881 | 7.439e-12 | 0 | 7.439e-12 | 1.110e-16 |
| p=0.5 | `s_tv` | 0.4 | 0.4 | 2.565e-14 | 0 | 2.565e-14 | 1.110e-16 |
| p=0.5 | `s_wasserstein` | 0.49 | 0.49 | 3.131e-14 | 0 | 3.131e-14 | 0 |
| p=0.9 | `sa_kl` | 0.476446736410 | 0.476446736387 | 2.352e-11 | 3.645e-10 | 3.352e-10 | 6.542e-10 |
| p=0.9 | `sa_fk` | 0.476429773938 | 0.476429773960 | 2.289e-11 | 4.317e-10 | 4.297e-10 | 7.771e-10 |
| p=0.9 | `sa_tv` | 0.444444444390 | 0.444444444444 | 5.396e-11 | 4.317e-10 | 4.857e-10 | 7.771e-10 |
| p=0.9 | `sa_wasserstein` | 0.494444444439 | 0.494444444444 | 5.397e-12 | 4.317e-10 | 3.982e-10 | 7.771e-10 |
| p=0.9 | `s_kl` | 0.476446736387 | 0.476446736387 | 1.656e-13 | 3.714e-10 | 3.488e-10 | 6.665e-10 |
| p=0.9 | `s_fk` | 0.476429773934 | 0.476429773960 | 2.637e-11 | 4.281e-10 | 4.298e-10 | 7.705e-10 |
| p=0.9 | `s_tv` | 0.444444444390 | 0.444444444444 | 5.396e-11 | 4.317e-10 | 4.857e-10 | 7.771e-10 |
| p=0.9 | `s_wasserstein` | 0.494444444439 | 0.494444444444 | 5.415e-12 | 4.317e-10 | 3.983e-10 | 7.771e-10 |

判断：24/24 gain、24/24 unique bias 和 24/24 Lemma 23 checks **通过**。解析 Bellman 公式覆盖全部 20 个 n 的最大 residual 为 `2.842e-14`。

## 3. Large-scale 8 组 truth

所有行 `bias[0]=0`。`saved residual` 是生产记录值；`ind residual` 使用独立 operator；`local diff` 是同一保存 bias 上 production/reference Bellman local value 最大差；`witness viol` 是 probability/support/budget/epigraph 最大违反。

| model | saved gain | raw independent interval | width | saved residual | ind residual | local diff | witness viol | 状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sa_kl` | 0.570352631128951 | [0.570352631069736, 0.570352631170641] | 1.009e-10 | 4.773e-11 | 5.921e-11 | 1.924e-11 | 3.835e-15 | **通过** |
| `sa_fk` | 0.570451982349498 | [0.570451982299962, 0.570451982397263] | 9.730e-11 | 4.954e-11 | 4.954e-11 | 5.485e-14 | 3.341e-15 | **通过** |
| `sa_tv` | 0.524606307500004 | [0.524606307492931, 0.524606307704501] | 2.116e-10 | 2.045e-10 | 2.045e-10 | 4.818e-14 | 5.619e-13 | **通过** |
| `sa_wasserstein` | 0.565543665202551 | [0.565543665171935, 0.565543665328104] | 1.562e-10 | 1.255e-10 | 1.256e-10 | 5.451e-14 | 4.729e-13 | **通过** |
| `s_kl` | 0.570356284298736 | [0.570356284252560, 0.570356284497635] | 2.451e-10 | 2.018e-10 | 1.989e-10 | 2.178e-11 | 1.798e-15 | **通过** |
| `s_fk` | 0.570453691177505 | [0.570453691152703, 0.570453691387805] | 2.351e-10 | 2.103e-10 | 2.103e-10 | 2.246e-11 | 8.142e-15 | **通过** |
| `s_tv` | 0.485693505165636 | [0.485693505088581, 0.485693505169670] | 8.109e-11 | 7.706e-11 | 7.706e-11 | 3.061e-11 | 1.776e-15 | **通过** |
| `s_wasserstein` | 0.516713055461738 | [0.516713055399542, 0.516713055439558] | 4.002e-11 | 5.577e-11 | 6.220e-11 | 3.016e-11 | 3.258e-13 | **通过（经验包络）** |

Bias 判断：8/8 的 normalized Bellman equation 和返回选择规则 **通过**；normalized bias 唯一性 **待验证**。不能从窄 gain interval 或多初始化数值接近直接推出向量唯一性。

## 4. Discounted solver 数值尺度

### Hard 全量

- 14,400/14,400 empirical rows 的独立二状态 scaled vector 通过 `5e-9` 阈值。
- 最大 scaled-vector 差 `1.015050145e-9`；独立 discounted Bellman residual 最大 `5.684e-14`。
- 用独立 value 和 gain 替换保存值后，raw error 最大变化 `1.203131150e-9`。
- 与每 curve 最小 trial error 的最坏比值 `4.319e-7`；与最小 mean error 的最坏比值 `3.579e-7`；slope 最大变化 `7.03e-9`。

结论：当前数值误差不会可见地改变 hard 曲线、最小误差点或 slope。

### Large 分层候选

固定清单为 `n=100,3562,100000`、`replicate=0`、`sample_index=0,300,580`，每点八模型共 24 条。

- 最大 independent raw Bellman residual `9.422791436e-10`。
- 换成当前图报告的 scaled-value 单位后最大 `8.392788686e-11`。
- production/reference local operator difference 最大 `3.772e-11`。
- 保存 residual 与独立 residual 最大差 `1.560e-11`。
- 实际 `|V|` 最大约 `180.479`，payoff span 最大约 `1.048`，覆盖最高折扣的实际数值尺度。

large 图上最小保存 mean error 约 `4.247e-5`，最小单 trial error 为 `3.206e-5`；两者均比抽检最大 scaled residual 大约六个数量级。结论是分层抽检未发现会影响图的数值误差；由于不是 4,800 条全量独立重解，不能把这一比例解释为所有行的严格误差上界。

## 5. 对结果的影响与行动

- **无需重采样。** Counts、random streams 与 empirical kernels 已全量认证。
- **无需因 truth/operator 错误而重算当前 results。** 32 truths 全过，hard discounted 全量过，large 分层候选过。
- **建议仅重新汇总/重绘。** 从已有 raw/scaled data 加 paired CI、error decomposition，并把 hard fit line 限制到 `n>=1000`；不需要重新求解 MDP。
- **若改变数值运行时或 operator 源码后正式 rerun，必须使 truth cache invalidation 包含依赖版本，并记录新的完整 lineage。**

完整机器可读记录见：`operator_truth_checks.csv`、`operator_large_scale_discounted_checks.csv`、`hard_instance_audit_results.json`、`hard_instance_row_differences.csv`。
