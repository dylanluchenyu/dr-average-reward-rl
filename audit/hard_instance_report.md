# DR-AMDP hard-instance 独立二状态、采样与结论边界审计

审计日期：2026-09-12（Asia/Hong_Kong）  
审计范围：仅 hard-instance；未修改生产代码，未覆盖 `results/`，未调用生产 robust oracle。  
机器可读证据：`audit/hard_instance_audit_results.json`、`audit/hard_instance_row_differences.csv`、`audit/hard_instance_curve_diagnostics.csv`。  
复现程序：`audit/two_state_reference_audit.py`。

## 1. 结论先行

| 审计项 | 判断 | 证据摘要 |
|---|---|---|
| hard-instance 的 (P,R) 与状态/奖励方向 | **通过** | `instance.npz` 的 3 个 case 均逐元素等于 `HardInstance.transition/reward` 所述二状态模型。 |
| 24 组 population gain | **通过** | 独立 binary KL/f2/TV/W2 端点与二状态闭式解的最大差为 (4.858\times10^{-10})。 |
| 24 组 normalized bias | **通过** | 本实例中 (a+b>0)，归一化 bias 唯一；最大向量差为 (3.897\times10^{-9})。 |
| Lemma 23 gain interval | **通过** | 用独立算子代入保存 bias，24/24 个解析 gain 均在区间内；最大区间宽 (7.794\times10^{-10})。 |
| 14,400 条 empirical discounted scaled value | **通过** | 全量逐行解析重算；最大 (ell_\infty) 差 (1.015\times10^{-9}<5\times10^{-9})。 |
| raw `error` 与独立 truth | **通过** | 保存 error 的内部逐元素回算差为 0；换成独立 value 与 truth 后，最大变化 (1.203\times10^{-9})。 |
| hard sampling/seed/counts | **通过（实现与可重建性）** | 1,800 个 seed 全部唯一且可重建；1,800 份 counts 均逐元素精确 replay；每个 ((s,a)) 行和均为 (n)。 |
| 模型间 sampling design | **通过，但必须称为 paired** | 每个 sample 只抽一次 (\widehat P)，八个模型共享；不是 8 倍独立重复。 |
| 当前 8 张图的数值来源 | **通过** | 曲线数据与独立二状态结果一致；已有数值误差远低于最小 trial error。 |
| “验证 (n^{-1/2}) 统计率” | **表述需收缩** | 图画的是 total error；无采样的 discount-to-average 项自身已有约 (-1/2) slope。 |
| “minimax hard/tight instance” | **不支持** | 当前对称两动作模型不同于 PDF Appendix F 的单动作、非对称、半径依赖 tightness construction。 |
| “一般 Wasserstein geometry” | **不支持** | 当前仅为 (ell=2,d=1) 的离散等距离 metric；数值上精确归约为 TV radius (0.01)。 |
| 与目标 `manuscript(1).pdf` 的文件身份 | **待验证** | 未找到该原文件名；找到标题和内容匹配的 41 页候选 PDF，但只能认证其内容，不能认证附件身份。 |
| 候选 PDF 中已有实验段落/图 | **发现问题** | PDF 第 11 页的 Section 5 只有 “Numerical Experiments” 标题，没有正文、图、caption 或实验结论。 |

因此，对 hard-instance 当前保存数据的结论是：**数值和随机流均通过独立复核，无需重采样或重跑 solver；投稿风险集中在论文尚未写入实验，以及可能过度解释 total-error slope、W2 范围和 “hard/tight” 身份。**

## 2. 证据冻结与手稿边界

### 2.1 当前代码与数据快照

审计开始时的 Git revision 为：

```text
82849dece9326a8c58af0e46c25e12bfaa278c57
```

关键源码 SHA-256：

| 文件 | SHA-256 |
|---|---|
| `environments.py` | `f492a2dd9460c9bbf61cb6acf2b65eafbbae294e25e79c353adaf57a2656da98` |
| `run.py` | `e8330c5fb19d787129cff44f14017cc1461dac1dce6a7b17935cd864245ea085` |
| `sampling.py` | `69b1fff956d9c6770da8ff3a97438de29d521c902419ef59612d0796f0182b5e` |
| `seeding.py` | `6b306f9c325a20590364594b964d833b50e472a46950b320b40244f75399f3e5` |
| `robust_bellman.py` | `dfc8732cfd0c1565da7b914f4f85e30d63831809bb93d6b88e83b7ef53c71b23` |
| `results.py` | `69a0f12e1e2bb110f355c86b17057e37bcd8011672929b5bf5f380dc0ae8cc17` |
| `configs/hard-instance.json` | `03c4d3fd197a8aa3d1230fbbe800fa87b10d65ebef93b3b78cb4d9b022f12d8c` |

hard-instance 输入与结果 SHA-256：

| 文件 | SHA-256 |
|---|---|
| `instance.npz` | `8e87cd38ac8c0147eeaa841652725dc6f6ce02ec9b0a5fa605985b229e220a4f` |
| `truth.json` | `9bc45f5c060d6395d6b2b1d4509d920d7be2647cd61b0a6fba6b70d197e9fbb8` |
| `samples.npz` | `24cd98d9149b7f95a13df84ccb4ff3546c22c732d0ea8ae073e833efa08bf272` |
| `raw_results.csv` | `ade0a5793fbd75d6236994a753732b0de3adbe0dc128c4e6c78dbed34be671e8` |
| `summary_results.csv` | `897b350bad933268088c65c6756d235bf4c8022b30c7fa1653c8435f19b0ef3c` |
| `slope_results.csv` | `1ed1565006f85300e4fa5d21cc11ba84cb86db233445b7d790a05f9198af70ae` |
| `metadata.json` | `ef2b1f8a071e26229c8d955c56aba401ddf6463e71070321abaa4c446dd64c7a` |

`metadata.json` 记录 Python 3.11.15、NumPy 1.26.4、SciPy 1.11.4。其六个源码 hash 与本次审计时的当前文件逐项一致。它没有记录 Git commit，因此不能仅凭 metadata 断言结果来自 revision `82849de...`；能确认的是记录的源码字节与当前源码字节一致。

`truth.json` 的 cache key 包含：完整 `instance.npz` hash（因而同时覆盖 (P,R)）、solver 配置、完整 `ModelSpec`（包含半径、(k,ell,d)）及 `robust_bellman.py` hash。它没有把 Python/NumPy/SciPy 版本纳入 cache key，且 raw CSV/NPZ/PNG 本身没有再嵌入 truth/data hash 链。故 README 中的 `dea267a`、`schema_version=2`、`bellman_method=validated_specialized_bellman_operator` 均未被当作正确性证明；本报告的认证来自对当前文件的全量独立复算。

### 2.2 手稿候选

没有在附件目录或项目树中找到名为 `manuscript(1).pdf` 的文件。找到的候选为：

```text
/Users/luchenyu/Project/6a1ebbd8dca99195f7341ff3/manuscript/out/manuscript.pdf
SHA-256: 6c1d783aab024b2dfa28e18ab98de12e1a1ae8f8f04a9ab645e97f25f6fd285d
41 pages; generated 2026-09-09 14:49:14 HKT
```

其标题与 README 完全一致，且包含所要求的 Algorithm 2、Lemma 23、Assumptions 1/2、Theorems 2/4、Appendix F，因此本报告把它作为**内容匹配候选**读取。由于原始文件名不同，不能证明它就是用户所指附件的同一字节版本。

候选 PDF 的关键内容（均已逐页渲染核看）：

- 第 4--7 页：(z_{s,a}(x)=r(s,a,x)+\gamma V(x))，KL/fk/TV/Wasserstein 定义，KL/fk 的 (q\ll p)，S-rec 的共享预算 (|A|\delta) 或 (|A|\delta^\ell)。
- 第 8 页：Assumption 1/2。
- 第 9 页：Algorithm 1 明确要求每个 ((s,a)) 独立抽 (n) 次，并让同一个 (q) 同时作用于 transition-dependent reward 与 continuation value。
- 第 10 页：Algorithm 2 取 (\gamma_n=1-1/\sqrt n)，返回 ((1-\gamma_n)\widehat V^*_{\gamma_n})；Theorem 2 给出 gain-estimation 高概率上界。
- 第 11 页：Theorem 4 的更强 divergence 半径条件；同页 Section 5 只有标题，实验正文为空。
- 第 35 页：Lemma 23 的 gain sandwich。
- 第 39 页：TV/Wasserstein span-bound tightness construction；它是单动作、非对称、依赖半径的模型。

## 3. 独立二状态参考的数学依据

### 3.1 当前 hard-instance，而非 Appendix F 构造

源码 `environments.py:26-39` 和保存的 `instance.npz` 均给出

\[
P(\cdot\mid0,a)=(1-p,p),\qquad
P(\cdot\mid1,a)=(p,1-p),
\]

\[
R(0,a,x)=1,\qquad R(1,a,x)=0,
\]

其中 (p\in\{0.1,0.5,0.9\})，两动作 nominal rows 相同。保存的三组 (P,R) 与该数组顺序逐元素完全一致。

设 worst-case cross probabilities 为

\[
a=Q(1\mid0),\qquad b=Q(0\mid1).
\]

因最优值必有 (V(0)>V(1))，state 0 的 adversary 增大 (a)，state 1 的 adversary 减小 (b)。Bellman 方程化为

\[
V_0=1+\gamma[(1-a)V_0+aV_1],\qquad
V_1=\gamma[bV_0+(1-b)V_1].
\]

因此，令

\[
D_\gamma=1-\gamma+\gamma(a+b),
\]

则

\[
V_0-V_1=\frac1{D_\gamma},\qquad
(1-\gamma)V=
\left(
\frac{1-\gamma+\gamma b}{D_\gamma},
\frac{\gamma b}{D_\gamma}
\right).
\]

当 (a+b>0) 时，population average solution 为

\[
g^*=\frac{b}{a+b},\qquad
u^*(0)=0,\quad u^*(1)=-\frac1{a+b},\quad
\operatorname{Span}(u^*)=\frac1{a+b}.
\]

本次 24 个 population cell 全部满足 (a+b>0)，故归一化 bias 的向量比较在这里有意义。

### 3.2 Binary ambiguity endpoints

参考程序直接实现而未调用任何 production helper：

- KL：
  \[
  D_{\rm KL}(q\Vert p)=q\log\frac qp+(1-q)\log\frac{1-q}{1-p},
  \]
  对 ([0,p]) 和 ([p,1]) 分别做 180 次二分；(p\in\{0,1\}) 时严格执行 support 限制；端点饱和分别用 (-\log(1-p)\le\delta) 和 (-\log p\le\delta) 判断。
- (f_2)：
  \[
  D_{f_2}(q\Vert p)=\frac{(q-p)^2}{2p(1-p)},
  \]
  所以位移为 (\sqrt{2\delta p(1-p)})，并对 0/1 与 support 端点显式处理。
- TV：binary 情形 (d_{\rm TV}(q,p)=|q-p|)，允许移入 nominal support 外。
- 当前 W2：在 (\rho(x,y)=d\mathbf 1\{x\ne y\}) 下，
  \[
  W_\ell(q,p)^\ell=d^\ell d_{\rm TV}(q,p).
  \]
  因而配置 (\delta=0.1,\ell=2,d=1) 的有效 TV radius 为 (0.01)，不是 (0.1)。

### 3.3 SA 与 S 的 empirical 处理

参考程序不合并两个 empirical action rows。

SA-rec：

\[
a=\min_{a_c}\max\{q(1):D(q\Vert \widehat p_{0,a_c})\le\delta\},
\]

\[
b=\max_{a_c}\min\{q(0):D(q\Vert \widehat p_{1,a_c})\le\delta\}.
\]

S-rec：以共享预算 (A\delta)（W2 为 (A(\delta/d)^\ell)）直接求

\[
a=\max_{\sum D\le A\delta}\min_{a_c}q_{a_c}(1),\qquad
b=\min_{\sum D\le A\delta}\max_{a_c}q_{a_c}(0).
\]

具体做法是对共同 threshold 二分，并把使每行动到 threshold 所需的最小 binary divergence 相加。这正是原始 coupled-budget 问题，而不是每动作各给 (\delta)，也不是 deterministic-controller 近似。

population 中各动作的 nominal row 和 payoff 相同。对任意联合可行 ((q_a))，凸性给出 (D(\bar q\Vert p)\le A^{-1}\sum_aD(q_a\Vert p)\le\delta)，且 (max_a q_a[z]\ge\bar q[z])；反向可令所有 (q_a) 等于同一个 SA 最优解。因此 population S 与 SA 的局部值相同。本次独立结果中四个 family 的最大 SA/S 解析差均不超过 (1.12\times10^{-16})。这**不**推出 empirical SA/S 相同，因为各 action row 是独立采样的。

## 4. Population truth 全量认证（24/24）

下表每行同时适用于同 family 的 SA 与 S population problem：

| (p) | family | (a) | (b) | (g^*) | (\operatorname{Span}(u^*)) |
|---:|---|---:|---:|---:|---:|
| 0.1 | KL | 0.144950435023 | 0.060411256691 | 0.294170038175 | 4.869457354267 |
| 0.1 | (f_2) | 0.142426406871 | 0.057573593129 | 0.287867965644 | 5 |
| 0.1 | TV | 0.2 | 0 | 0 | 5 |
| 0.1 | W2, unit discrete | 0.11 | 0.09 | 0.45 | 5 |
| 0.5 | KL | 0.570592570273 | 0.429407429727 | 0.429407429727 | 1 |
| 0.5 | (f_2) | 0.570710678119 | 0.429289321881 | 0.429289321881 | 1 |
| 0.5 | TV | 0.6 | 0.4 | 0.4 | 1 |
| 0.5 | W2, unit discrete | 0.51 | 0.49 | 0.49 | 1 |
| 0.9 | KL | 0.939588743309 | 0.855049564977 | 0.476446736387 | 0.557215342714 |
| 0.9 | (f_2) | 0.942426406871 | 0.857573593129 | 0.476429773960 | 0.555555555556 |
| 0.9 | TV | 1 | 0.8 | 0.444444444444 | 0.555555555556 |
| 0.9 | W2, unit discrete | 0.91 | 0.89 | 0.494444444444 | 0.555555555556 |

说明书给出的两个检查点均被确认：

- (p=0.1,delta_{TV}=0.1)：(g^*=0)，span (=5)。
- (p=0.1,delta_{W2}=0.1,ell=2,d=1)：(g^*=0.45)，span (=5)。

全量差异：

- 最大 saved-vs-reference gain 差：(4.8578475\times10^{-10})（`p=0.1/s_tv`）。
- 最大 saved-vs-reference bias 差：(3.8969503\times10^{-9})（`p=0.1/s_fk`）。
- 用保存 bias 经独立 Bellman 算子形成的 Lemma 23 区间，最大宽度 (7.7939011\times10^{-10})；24 个解析 gain 全部落入对应区间。
- 对全部 20 个 (n) 的 population discounted closed form 回代，最大 Bellman residual (2.8422\times10^{-14})。

## 5. 14,400 条 empirical discounted 结果全量认证

实际配置有 3 cases、20 个去重 (n)、30 trials、8 models，因此应有 1,800 个 empirical kernels 和 14,400 条 raw rows；保存形状与数量完全吻合。

NPZ 模型顺序是：

```text
sa_kl, sa_fk, sa_tv, sa_wasserstein,
s_kl,  s_fk,  s_tv,  s_wasserstein
```

审计按 CSV 的 `(sample_index, model_index)` 显式关联 NPZ，没有使用 CSV 行顺序，也没有假定字母序。所有 `(sample_index,model_index)` 唯一且完整；每个 sample 恰有八条模型记录。

全量结果：

- 14,400/14,400 条 reference scaled vectors 通过 (5\times10^{-9}) 的预先声明比较容差。
- 最大 scaled-vector 差 (1.0150501\times10^{-9})，位置为 raw CSV 第 4648 行、`sample_index=580`、`model_index=6`、`p=0.1/s_tv/n=100000/trial=10`。
- 独立 discounted 解回代最大 Bellman residual (5.6843\times10^{-14})。
- CSV `error = max_s |scaled_value[s]-gain_saved|` 的 14,400 次回算差全部为 0。
- 把 value 和 gain 均换成独立参考后，单行 error 相对保存 error 的最大变化为 (1.2031312\times10^{-9})。
- 逐行检查
  \[
  E_{\rm total}\le E_{\rm stat}+E_{\rm discount}
  \]
  的最大 violation 为 0。

参考程序确实走了不同的 SA/S empirical 分支，而非换标签复用同一答案：1,800 个 samples 中，KL 与 (f_2) 各有 1,773 个、TV 有 1,760 个、W2 有 1,785 个样本的 SA/S 解析结果不同。四类的最大 SA/S scaled-value 差依次为 0.06334、0.06569、0.18947、0.04395。population SA/S 仍相同，二者并不矛盾：population action rows 对称，empirical action rows 一般不对称。

对每条 curve，把“观测到的最大 saved/reference scaled 差 + saved/reference gain 差”作为保守的**经验交叉检查量**（不是形式化数值误差证书），它与该 curve 最小 trial error 的最大比值仅 (4.319\times10^{-7})，与最小 mean error 的最大比值仅 (3.579\times10^{-7})。因此，在当前 hard 数据上，已观察到的 truth/discounted 数值差异不足以改变最小误差点、模型比较或可见 slope。用独立 truth 重算 slope 后，与保存 slope 的最大差为 (7.03\times10^{-9})。

完整逐行定位见 `hard_instance_row_differences.csv`，逐 (n) 的 total/stat/discount 分解见 `hard_instance_curve_diagnostics.csv`。

## 6. 两个外层求解器的 hard-instance 专项判断

### 6.1 Centered discounted recovery：通过

`robust_bellman.py:507-523` 的实际流程是：

1. 在同一个 (h) 上计算 `bellman_h=T_gamma(h)`；
2. 由同一个 increment `bellman_h-h` 取 midpoint (c)；
3. 在更新 (h) 前恢复 (V=h+c/(1-\gamma)\mathbf1)；
4. 返回 `scaled_value=(1-gamma)*h+c`；
5. 对完整 (V) 再算 Bellman residual。

由平移等变性，

\[
T_\gamma\!\left(h+\frac{c}{1-\gamma}\mathbf1\right)
-\left(h+\frac{c}{1-\gamma}\mathbf1\right)
=T_\gamma(h)-h-c\mathbf1.
\]

因此代码中不存在可见的 off-by-one 或 offset 恢复错误。14,400 条解析值一致性是对保存结果的直接实证认证。这里的 (h) 是 discounted relative vector，不应被称为 average-reward bias。

对于一般误差界，若独立 oracle 误差有严格上界 (\epsilon_{oracle})，才可写

\[
\|\widetilde V-V_\gamma^*\|_\infty
\le\frac{r_\gamma+\epsilon_{oracle}}{1-\gamma},\qquad
\|(1-\gamma)(\widetilde V-V_\gamma^*)\|_\infty
\le r_\gamma+\epsilon_{oracle}.
\]

生产 `dual_tol` 和 padding 不是形式化 interval certificate；本报告不把它们冒充 (\epsilon_{oracle})。本报告能给的是直接独立解差和 reference residual。

### 6.2 Population average reward/bias：通过（限本二状态族）

`robust_bellman.py:538-550` 使用 (U_{j+1}=T(U_j))，停止量是 increment span；gain 取 (U_{j+1}-U_j) 的 midpoint，bias 使用 (U_{j+1}) 并令首坐标为 0，然后重新计算 Bellman residual。也就是说 gain 来自最后一次 increment，而 bias 是该次更新后的 iterate；源码随后显式 residual 检查，未仅依赖 optimizer success。

本次独立结果说明：

- 24 个 gain/bias 均与唯一 normalized closed form 一致；
- 独立算子下保存 bias/gain 的最大 residual 为 (4.858\times10^{-10})；
- 最大迭代数未触发，truth 均标记 converged；
- 本实例最长约 94 次迭代，未见 raw-offset 导致的可观察消减问题。

历史文件未保存每一步 raw (U_j)，所以不能事后重建每一步浮点轨迹；该限制不影响对最终 24 个结果的独立认证。

## 7. 采样与 RNG 审计

### 7.1 源码链路

- `seeding.py:17-28`：hard case seed 只由 `(base_seed, p_code, n, replicate)` 经 `SeedSequence` 派生；不含 worker、输出路径或 model 顺序。
- `sampling.py:22-27`：每个 task 新建 `default_rng(seed)`，然后对每个 `(state,action)` 顺序调用一次 multinomial；没有 pseudocount、平滑、强制补 support 或 good-event 重采样。
- `run.py:168-204`：先抽一次 `empirical,counts`，再进入八模型循环，因此同一 sample 的八模型合法共享 (\widehat P)。
- `run.py:230-244`：每个 `(case,n,replicate)` 单独成为一个 task，`executor.map` 仅调度；随机流已由 task-specific seed 固定。

### 7.2 保存数据的逐样本 replay

- 1,800/1,800 个保存 seed 与独立 SeedSequence 派生完全相同。
- 1,800/1,800 份 counts 在 NumPy 1.26.4 语义下逐元素重建相同。
- 1,800 个 seed 全部唯一。
- 每个 `(s,a)` 的计数和恰为 (n)；无负数，dtype 为整数。
- 3,600 个“同 state 下两 action 行”中，3,383 对不同，217 对因离散计数偶然相同；只有 15/1,800 个 sample 的两个 state 上 action 计数块都相同。该少量相同不能反证独立采样，而大量不同直接排除了“复制 action row”的实现。
- empirical 中出现的 0/1 行未被补回 support；binary reference 对这些端点显式采用 KL/f2 support 限制，并仍与保存 value 全量一致。

### 7.3 描述性分布检查

每个 (p) 汇总 31,235,760 个 Bernoulli cross-transition draws；观察均值和以理论方差标准化的 aggregate deviation 为：

| (p) | empirical mean | aggregate z-score |
|---:|---:|---:|
| 0.1 | 0.09989534 | -1.950 |
| 0.5 | 0.49997378 | -0.293 |
| 0.9 | 0.90008372 | 1.560 |

small-(n) 漏采也与机制量级一致。例如 120 个 (p=0.1,n=10) binary rows 中，cross event 零计数观察 49 次，期望 (120(0.9)^{10}=41.84)；对称的 (p=0.9) rare complement 零计数观察 40 次，期望同为 41.84。逐 (n) 的均值、方差比和漏采期望/观察数均保存在 JSON。

这些统计量只是 sanity check；“独立”主要由逐行独立调用和独立 seed 设计建立，不能由一次非显著检验来证明。精确 replay 认证的是当前实现和保存数据一致，不是对伪随机数生成器做密码学认证。

### 7.4 配对设计的推论

八个模型共享每个 sample 的同一 (\widehat P)。因此：

- 比较 SA/S 或不同 ambiguity families 时应做 paired comparison；
- 不能把 14,400 rows 当作 14,400 个独立 kernels；独立 kernel 数是 1,800；
- 不能把八模型视为 8 倍重复数；
- 当前不同 (n) 使用不同派生 seed、不是共享前缀轨迹，故本报告的 slope bootstrap 在各 (n) 内独立重采样 trial，同时对八模型使用同一 resample index 以保留 pairing。

## 8. 理论条件对当前 hard cases 的适用范围

设 (p_\wedge=\min(p,1-p))，(S=A=2)。

### 8.1 Assumptions 1/2

所有 12 个 divergence `(case,model)` 均满足候选 PDF 第 8 页 Assumption 1 的基本严格半径条件：

- KL：SA 为 (\delta<-\log(1-p_\wedge))，S 为 (\delta<-\log(1-p_\wedge)/A)；
- (f_2)：SA 为 (\delta<p_\wedge/2)，S 为 (\delta<p_\wedge/(2A))。

所有 TV/W2 cell 均有 (\delta>0)，满足 Assumption 2。当前 nominal two-state chains 在三个 (p) 下均 irreducible，因而 nominal weak communication 没有疑义。

### 8.2 Theorem 4 的更强条件

候选 PDF 第 11 页的更强半径要求在 `p=0.1` 与 `p=0.9` 的 `s_kl`、`s_fk` 上**不成立**：配置 (delta=0.01)，而上界是 (p_\wedge/(8A)=0.00625)。其余 hard divergence cells 满足该更强条件。

这不否定 Algorithm 2 或 Theorem 2：上述四个 cell 仍满足 Assumption 1，且其实际 gain/bias 已被独立求出。它只意味着不能对这四条曲线援引 Theorem 4 的显式 divergence span bound。

### 8.3 Theorem 2 的样本量条件

候选 PDF 第 10 页要求

\[
n\ge \frac{16}{p_\wedge}\log\frac{2S^2A}{\beta}
=\frac{16}{p_\wedge}\log\frac{16}{\beta}.
\]

配置中没有 β，所以不能把任意具体 $n$ 宣称为“已满足论文高概率前提”。仅作数值示例，若 $β=0.05$，整数门槛为：

- (p=0.1,0.9)：(n\ge923)，实际 grid 从 1274 起满足；
- (p=0.5)：(n\ge185)，实际 grid 从 298 起满足。

这个 $β=0.05$ 不是原配置的一部分，不应写成实验既定置信度。

## 9. Error decomposition 与 slope 审计

本报告对每条 raw row 计算

\[
E_{\rm total}=\|(1-\gamma_n)\widehat V^*_{\gamma_n}-g^*\mathbf1\|_\infty,
\]

\[
E_{\rm stat}=(1-\gamma_n)\|\widehat V^*_{\gamma_n}-V^*_{\gamma_n}\|_\infty,
\qquad
E_{\rm discount}=\|(1-\gamma_n)V^*_{\gamma_n}-g^*\mathbf1\|_\infty.
\]

其中 (E_{\rm discount}) 使用 (\widehat P=P) 的解析对照，覆盖所有 (n) 和全部 24 条 curve。以下 OLS 均只用 (n\ge1000) 的 10 个实际点。95% 区间是 2,000 次按 `(case,n)` 分层、模型间保持配对的 trial bootstrap；它反映固定三个 MDP 条件下的 sampling uncertainty，不包括环境间不确定性。

| case | model | total slope | bootstrap 95% CI | stat slope | no-sampling discount slope |
|---|---|---:|---:|---:|---:|
| p=0.1 | `sa_kl` | -0.4731 | [-0.4874, -0.4576] | -0.4652 | -0.4801 |
| p=0.1 | `sa_fk` | -0.4726 | [-0.4870, -0.4570] | -0.4650 | -0.4795 |
| p=0.1 | `sa_tv` | -0.4752 | [-0.4867, -0.4638] | -0.4638 | -0.4795 |
| p=0.1 | `sa_wasserstein` | -0.4689 | [-0.4836, -0.4529] | -0.4568 | -0.4795 |
| p=0.1 | `s_kl` | -0.4840 | [-0.4983, -0.4691] | -0.4746 | -0.4801 |
| p=0.1 | `s_fk` | -0.4835 | [-0.4978, -0.4687] | -0.4742 | -0.4795 |
| p=0.1 | `s_tv` | -0.4777 | [-0.4852, -0.4704] | -0.4879 | -0.4795 |
| p=0.1 | `s_wasserstein` | -0.4777 | [-0.4890, -0.4653] | -0.4781 | -0.4795 |
| p=0.5 | `sa_kl` | -0.4926 | [-0.5142, -0.4703] | -0.4840 | -0.5000 |
| p=0.5 | `sa_fk` | -0.4925 | [-0.5142, -0.4702] | -0.4839 | -0.5000 |
| p=0.5 | `sa_tv` | -0.4926 | [-0.5142, -0.4703] | -0.4806 | -0.5000 |
| p=0.5 | `sa_wasserstein` | -0.4934 | [-0.5155, -0.4712] | -0.4887 | -0.5000 |
| p=0.5 | `s_kl` | -0.4987 | [-0.5180, -0.4799] | -0.5080 | -0.5000 |
| p=0.5 | `s_fk` | -0.4988 | [-0.5182, -0.4799] | -0.5080 | -0.5000 |
| p=0.5 | `s_tv` | -0.4968 | [-0.5162, -0.4776] | -0.5115 | -0.5000 |
| p=0.5 | `s_wasserstein` | -0.5010 | [-0.5202, -0.4832] | -0.5115 | -0.5000 |
| p=0.9 | `sa_kl` | -0.4955 | [-0.5114, -0.4793] | -0.4755 | -0.5024 |
| p=0.9 | `sa_fk` | -0.4955 | [-0.5114, -0.4792] | -0.4756 | -0.5024 |
| p=0.9 | `sa_tv` | -0.4975 | [-0.5137, -0.4817] | -0.4847 | -0.5024 |
| p=0.9 | `sa_wasserstein` | -0.4980 | [-0.5127, -0.4831] | -0.4860 | -0.5024 |
| p=0.9 | `s_kl` | -0.5072 | [-0.5193, -0.4958] | -0.5306 | -0.5024 |
| p=0.9 | `s_fk` | -0.5074 | [-0.5196, -0.4959] | -0.5314 | -0.5024 |
| p=0.9 | `s_tv` | -0.5053 | [-0.5162, -0.4947] | -0.5364 | -0.5024 |
| p=0.9 | `s_wasserstein` | -0.5048 | [-0.5164, -0.4936] | -0.5164 | -0.5024 |

关键解释：

1. 所有 total slope 点估计在 ([-0.5074,-0.4689])，可描述为“在该有限区间上与 (n^{-1/2})-like decay 一致”。
2. 只有 16/24 个 bootstrap 95% 区间包含精确的 (-0.5)；`p=0.1` 的 8 个区间均不包含。因此不宜说“统计上确认 exponent 恰为 (-1/2)”。
3. 无采样的 (E_{\rm discount}) slope 已在 ([-0.5024,-0.4795])。因此 total slope 接近 (-1/2) 不能单独证明 empirical transition estimation 的统计项达到了理论率。
4. 生产图没有 confidence intervals，且 `results.py:114-117` 把只由 (n\ge1000) 拟合的虚线画到 (n=10)。小于 1000 的线段是外推，caption 必须明示，或只在拟合域绘线。

## 10. 八图逐项结论边界

| 图 | 能支持 | 不能支持/须注明 |
|---|---|---|
| `sa_kl.png` | 三个固定二状态 case 上 SA-KL total gain-estimation error 的 mean curve 与拟合斜率。 | 不是 policy error；不是高概率 bound；小 (n) 虚线是外推。 |
| `s_kl.png` | 同上，并体现 independently sampled action rows 下 shared budget 的 empirical 结果。 | `p=0.1,0.9` 不满足 Theorem 4 的更强 S-KL radius；不能用该 theorem 的显式 span bound。 |
| `sa_fk.png` | 当前 (k=2) 半 Pearson (\chi^2) 模型的 total error。 | 不代表一般 (k)。 |
| `s_fk.png` | 当前 (k=2)、S-shared budget 的 total error。 | `p=0.1,0.9` 不满足 Theorem 4 的更强 S-f2 radius；不代表一般 (k)。 |
| `sa_tv.png` | TV 半-(L_1) 定义下的 total error；`p=0.1` population worst-case 有 (b=0)，包含非 irreducible adversarial optimizer。 | 仍不是 Appendix F tightness construction；实际 span 5，小于 (1/\delta=10)，未达到 tight bound。 |
| `s_tv.png` | S-rec 共享预算 (A\delta) 下的 empirical total error。 | population 与 SA 相同是 action symmetry，不是 rectangularity 普遍等价。 |
| `sa_wasserstein.png` | (W_2)、unit equidistant metric、radius 0.1 的结果。 | 必须披露它等价于 effective TV radius 0.01；不验证任意 ground metric。 |
| `s_wasserstein.png` | 同一 special metric 下、共享 effective TV budget (A\times0.01) 的结果。 | W2 与 TV 共用数值核心并不意味着图可宣称一般 Wasserstein geometry。 |

三条 (p) 曲线是三个固定 nominal MDP；30 trials 是条件于各固定 MDP 的 transition sampling，不是 90 个独立环境。`p=0.1/TV` 的一个 non-irreducible worst-case optimizer 可作为“并非只测试 irreducible adversary”的有限例证，但不能据此宣称实验验证了 weak communication 的全部一般性或复杂 transient-state 结构。

## 11. 建议用于正文的安全表述

可由当前数据直接支持的最强表述是：

> On three fixed two-state MDPs and across all eight implemented ambiguity-set/rectangularity combinations, the mean total gain-estimation error of the value component of Algorithm 2 decreases approximately as (n^{-1/2}) over the fitted range (n\ge1000), with log-log slopes between (-0.507) and (-0.469). Each trial uses one independently sampled empirical kernel shared across all eight models. These curves concern (|(1-\gamma_n)\widehat V^*_{\gamma_n}-g^*\mathbf1|_\infty); they do not isolate the statistical component, because the population discount-to-average term induced by (\gamma_n=1-n^{-1/2}) has a similar slope.

W2 结果应紧接一句：

> The Wasserstein experiments use (ell=2) and the unit equidistant ground metric. In this setting (W_2(q,p)^2=d_{\rm TV}(q,p)), so the configured Wasserstein radius (0.1) corresponds to an effective TV radius (0.01); the experiment does not test general state-space geometry.

不要使用下列说法：

- “the hard instance verifies the minimax lower bound / tightness construction”；
- “the slope verifies the high-probability sample-complexity theorem or its constants”；
- “the experiment validates policy suboptimality”；
- “30 trials are 30 independent MDPs”；
- “W2 radius 0.1 has the same mass-transfer budget as TV radius 0.1”；
- “SA and S are equivalent”，而应限定为 population action-symmetric case。

## 12. 投稿前最小修正清单

| 严重度 | 位置 | 问题与影响 | 最小行动 | 是否需重算 |
|---|---|---|---|---|
| 高 | 候选 PDF p.11, Section 5 | 当前实验节为空；投稿版无法把图与 Algorithm 2 或误差定义关联。 | 加入 hard-instance 正文、精确 metric/radius/sampling/error/fit 说明和 caption。 | 不需 solver 或采样；使用现有结果。 |
| 高 | hard-instance 命名与正文 | 当前模型不是 Appendix F tightness construction。若称 minimax-hard/tight，会构成事实错误。 | 改称 “two-state diagnostic/synthetic family”；明确与 Appendix F 分离。 | 不需；若确需 tightness 实验，应另建新实验。 |
| 高 | W2 图与 caption | 图内只显示 (delta=0.1)，未显示 effective TV radius 0.01，容易被误读为一般 W2 geometry。 | caption/正文写明 (ell=2,d=1) 及精确归约。 | 不需。 |
| 高 | slope 解释 | total error 混合 statistical 与 discount-to-average；当前图不能单独验证统计率。 | 把主张收缩为 total estimator 的 empirical (n^{-1/2})-like behavior；附分解图/表更好。 | 分解可由现有 counts/value 计算，不需重采样。 |
| 中 | `results.py:114-117` / 所有 hard 图 | (n<1000) 的拟合线是外推，但图中未标示拟合域。 | caption 明示，或只在 (n\ge1000) 绘制拟合线。 | 仅重绘，不需 solver。 |
| 中 | 所有 hard 图 | 只有 mean，无 CI；不同模型共享 (\widehat P)。 | 用 raw trials 加误差条/CI；跨模型比较保留 pairing。 | 仅重新汇总/绘图，不需 solver 或采样。 |
| 中 | theory discussion | 未配置 β；四个 S-divergence extreme-p cells 不满足 Theorem 4 强条件。 | 样本门槛保留关于 β 的表达式；若给示例要标“illustrative”；不要对四条曲线援引 Theorem 4。 | 不需。 |
| 低 | provenance | metadata 不记录 commit，truth cache 不包含数值库版本。 | 后续正式重跑时记录 commit、dirty state、NumPy/SciPy、全部输入/输出 hash。 | 当前快照已由本报告外部冻结；无需重跑。 |

## 13. 复现命令与判定阈值

```bash
python3 audit/two_state_reference_audit.py
```

默认阈值：saved scaled value (5\times10^{-9})，population gain (5\times10^{-9})，population bias (10^{-8})；binary root 使用 180 次二分。阈值高于生产 outer tolerance (10^{-9})，但最终同时报告实际差、解析 Bellman residual 和最坏行，不把阈值本身当正确性证明。

预期摘要：

```text
overall_pass: true
population_cells: 24
raw_rows: 14400
max_abs_gain_difference: 4.85784745762885e-10
max_abs_bias_difference: 3.896950317994197e-09
max_abs_scaled_value_difference: 1.015050144523126e-09
exact_count_replay_mismatches: 0
```

本审计没有调用 `robust_bellman.py`、`run.py`、`sampling.py`、`seeding.py`、`results.py` 或既有 `tests/two_state_reference.py`。生产源码仅作为待核对行为阅读；数值参考直接来自 binary ambiguity definitions、shared-budget threshold 与二状态 Bellman closed form。
