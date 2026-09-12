# 投稿前最小修正清单

本清单只提出修改建议；本审计没有改写生产代码、结果或论文。每项都区分“重新汇总/重绘”“重新求解”“重新采样”。

## P0 / 高严重度

### 1. 完成实验正文和附录，并重编译最终 PDF

- **论文位置**：冻结候选 PDF 物理页 11，Section 5；冻结后 source `manuscript/sections/NumericalExperiments.tex:9-25`。
- **源码关联**：`run.py:168-204`（采样、gamma、指标）；`results.py:43-91`（汇总/OLS）；两份 configs。
- **受影响数据/图**：全部 16 张图；hard 应在正文，large 应在附录。
- **证据/差异**：冻结 PDF 的 Section 5 只有标题。freeze 后 source 只加入 hard family definition，仍没有图、caption、实验设置、统计不确定性或 large appendix；且该 source 尚未编译进冻结 PDF。
- **复现**：核对 `audit/post_freeze_drift.md`；渲染最终新 PDF 并逐页检查 Section 5 和 appendix。
- **最小建议**：写清八模型、实际 radius、`f2`、`W2/ell=2/d=1`、每 `(s,a)` 的 n、paired `P_hat`、固定 MDP、`gamma_n`、total-error 定义、trial mean、fit domain 和 CI；引用 hard/large 图。
- **重算要求**：**不需重新求解或重新采样**。加入 CI/decomposition 时只需重新汇总或重绘。

### 2. 不把 total-error slope 写成纯 statistical-rate verification

- **论文位置/公式**：Algorithm 2 与 Theorem 2，`SRectangularAndSARectangularDR_AMDP.tex:184-243`；特别是 `gamma_n=1-n^{-1/2}` 与 `||(1/sqrt(n))Vhat-g1||_inf`。
- **源码关联**：`run.py:174,191-200`；`results.py:43-91`。
- **受影响数据/图**：全部 32 条 curves / 16 PNG。
- **独立结果差异**：hard no-sampling discount slopes 为 `[-0.5024,-0.4795]`；large 为 `[-0.5015,-0.4984]`。large `n=100000` 的 SA-KL discount term约 `2.42e-4`、mean total约 `2.71e-4`；S-TV约 `4.21e-5`、`4.25e-5`。因此 `-1/2` 可在无 sampling error 时出现。
- **复现**：`python audit/theory_statistics.py --bootstrap-draws 5000 --seed 20260912`；查看 `error_decomposition.csv` 和 `no_sampling_controls.csv`。
- **最小建议**：写成 “total estimator exhibits an n^{-1/2}-like empirical decay over the fitted range”；明确不能隔离 statistical component，也不验证 theorem constants/high-probability statement。
- **重算要求**：**仅重新汇总/重绘**；现有 counts/scaled values 足够。无需重新求解或采样。

### 3. 限定 theorem applicability

- **论文位置/公式**：Theorem 2 sample premise `SRectangularAndSARectangularDR_AMDP.tex:215-243`；Theorem 4 divergence radii `:319-368`。
- **源码关联**：`run.py:91-115`；`configs/hard-instance.json`；`configs/large-scale.json`。
- **受影响图**：hard 的 `s_kl,s_fk` 在 `p=.1,.9`；large 的四个 KL/f2 图；large 全部 n 对 Theorem 2 sample premise。
- **独立结果差异**：hard 四个 extreme-p S-divergence cells 不满足 Theorem 4。large 四个 divergence cells全部不满足。large `p_min=6.54975e-6`，`n` 门槛 `(16/p_min)log(24000/beta)`；即使 `beta->1` 下确界也约 `2.464e7 > n_max=1e5`。
- **复现**：查看 `audit/theory_conditions.csv`；命令同上。
- **最小建议**：基本 Assumption 和更强 Theorem 4 分开陈述；large 明称 theorem-premise 外的 empirical behavior。若给 `beta=.05` 门槛，标记为 illustrative，因为 config 未设置 beta。
- **重算要求**：**不需任何重算**。

### 4. 明确 W2 的特殊 metric 与 effective TV radius

- **论文位置/公式**：W definition 与 SA/S sets，`PreliminariesAndProblemFormulation.tex:404-449`；Theorem 3 的一般 metric 表述 `SRectangularAndSARectangularDR_AMDP.tex:255-299`。
- **源码关联**：`robust_bellman.py:40-64,448-452`；`run.py:111-114`。
- **受影响图**：`sa_wasserstein.png`, `s_wasserstein.png`（hard 与 large 共四图）。
- **独立结果差异**：14 个 fixed-marginal transport/routing checks 全过；`W_ell^ell=d^ell TV` 最大数值差 `4.441e-16`。当前 `delta=.1,ell=2,d=1` 的 effective TV radius 是 `.01`，不是 `.1`。
- **复现**：`PYTHONPATH=. python audit/operator_validate.py --output audit/operator_validation_results.json`；查看 `transport_identity`。
- **最小建议**：每个 W2 caption 明写 `ell=2`, unit equidistant metric, `W2^2=TV`, effective TV radius `.01`；不得称验证了一般 state-space geometry，也不得和 TV `.1` 解释为相同 ambiguity size。
- **重算要求**：**不需重算**。

### 5. 不把当前 hard family 写成 Appendix F tightness/minimax construction

- **论文位置/公式**：metric tightness remark `SRectangularAndSARectangularDR_AMDP.tex:301-305`；Appendix construction `MainResults.tex:570-642`；冻结后 hard definition `NumericalExperiments.tex:11-25`。
- **源码关联**：`environments.py:10-39`。
- **受影响图**：全部 8 张 hard 图及正文标题/caption。
- **独立结果差异**：当前实例是两动作、对称、nominal irreducible family；Appendix construction 是单动作、`S1` absorbing、其余 transient，且 `g*=1`。当前 `p=.1,TV` 的 span 为 5，而 `1/delta=10`，并未达到 metric bound。
- **复现**：`python audit/two_state_reference_audit.py`；查看 `hard_instance_report.md` 第 3--4 节。
- **最小建议**：实验叙述用 “two-state diagnostic/synthetic family”；如保留带文献的 “Hard MDP family” 名称，也必须明确它不是本文 Appendix F tightness example，不声称验证 minimax lower bound。
- **重算要求**：**不需重算**。若确实要验证 Appendix F tightness，则是新增实验，不能覆盖现有 curves。

## P1 / 中严重度

### 6. 限制 hard fitted line 的显示域

- **论文位置**：8 张 hard 图及 captions。
- **源码关联**：`results.py:72-90,94-117`；hard config 的 `fit_min_n=1000`。
- **受影响图**：全部 hard PNG。
- **独立结果差异**：OLS 只用 10 个实际点，首点 `n=1274`；当前虚线却从 `n=10` 开始。因此 `n<1000` 线段是外推，不是 fitted observations。
- **复现**：`python audit/data_reconciliation.py`；查看 `data_reconciliation_slopes.csv`。
- **最小建议**：把 `fit_ns` 起点设为第一个 fitted n，或在 caption 显式写 “line fitted on n>=1000 and extrapolated below the fit range”。
- **重算要求**：**仅重绘**；不需 solver/采样。

### 7. 加入不确定性并保留 paired design

- **论文位置**：16 张图/figure captions 和统计方法。
- **源码关联**：`run.py:168-204`；`results.py:43-91,112-117`。
- **受影响图**：全部图，尤其任何 SA/S 或 family 间比较。
- **独立结果差异**：当前只画 mean/fitted line，无 CI。5,000-draw bootstrap：hard 仅 16/24 slope intervals 含 `-0.5`；large 0/8 含 `-0.5`。同一 sample 的八模型共享 `P_hat`，不能当八倍独立 repetitions。
- **复现**：`python audit/theory_statistics.py --bootstrap-draws 5000 --seed 20260912`；查看 `bootstrap_mean_intervals.csv`, `bootstrap_slope_intervals.csv`。
- **最小建议**：mean curve 加 trial bootstrap CI；模型差异使用 paired resampling。注明不同 n 使用独立 streams、不是 prefix-coupled samples。
- **重算要求**：**仅重新汇总/重绘**；不需 solver/采样。

### 8. 把 large-scale 结论限制为条件于一个固定 Garnet

- **论文位置**：large-scale appendix 和 captions。
- **源码关联**：`environments.py:45-60,63-84`；large config 只有 `instance_seed=20260828`。
- **受影响图**：全部 8 张 large PNG。
- **独立结果差异**：只有一个 `(20,30)` Garnet；600 empirical kernels 是条件于同一 P,R 的 transition-sampling trials，不是 20 个 environments。large divergence SA/S radii也不同，不能把曲线差异全归因于 rectangularity。
- **复现**：`python audit/data_reconciliation.py`；查看 manifest/cases/radii。
- **最小建议**：明确 “20 trials conditional on one fixed Garnet instance”；并列出不同 SA/S divergence radii。只有要主张跨环境 robustness 时才新增多个 instance seeds。
- **重算要求**：当前限定结论 **不需重算**；扩张为跨环境主张才需新 instance generation、solver 和 sampling。

### 9. 补齐 provenance 与 cache invalidation

- **论文位置**：reproducibility statement / artifact appendix。
- **源码关联**：`run.py:146-164,207-228`。
- **受影响产物**：未来 truth、samples、CSV、PNG；当前 bytes 已由 `freeze_manifest.json` 外部冻结。
- **独立结果差异**：metadata 的 source hashes 与当前源码一致，但没有 Git revision/dirty state；truth key 不含 Python/NumPy/SciPy；metadata 不含 truth/samples/CSV/PNG 的相互 lineage hashes。
- **复现**：`python audit/verify_freeze.py`。当前会额外检测到 freeze 后的手稿 source drift；实验文件仍匹配。
- **最小建议**：未来 formal run 写入 commit、dirty status、精确 dependency versions、config hash、所有输入/输出 hashes；truth key 纳入 runtime/solver dependency fingerprint。
- **重算要求**：当前数值 **不需重算**；在改变 solver/runtime 后的正式 run 才应重新计算 truth 并重建 lineage。

## P2 / 低严重度

### 10. 更新结构说明

- **位置**：README/solver guide 的 expected tree。
- **源码差异**：`load_cases()` 实际位于 `run.py:118-143`，不是 `environments.py`。
- **影响**：无数值影响；会干扰复现人员定位缓存/instance load 行为。
- **最小建议**：更新文档路径。
- **重算要求**：无。

## 明确不需要做的事

- 不要因为 CI、slope 或 caption 问题重新采样。
- 不要因为 hard fit-line 外推全面重跑 solver；直接用已有 summary 参数重绘。
- 不要把 `s_wasserstein` raw reference interval 的 `2.218e-11` 微小跨界当作 truth 错误；它小于独立/生产局部差并在显式经验包络内。
- 不要为本审计实现 arbitrary ground metric、general k 或 policy recovery；它们不属于当前投稿实验范围。
- 不要在正式输出目录上运行默认 full command 作为检查；非-smoke 成功后会原子替换已有 complete result directory。
