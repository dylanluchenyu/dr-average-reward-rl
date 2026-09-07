# Chen：陈梓君论文的历史参考代码

这个文件夹保存原项目中属于陈梓君论文的 Python 文件。代码内容没有重写，便于
你与原始实现逐行对照。它们是“参考资料”，不是 Lu 当前论文正式实验的入口。

## 文件作用

| 文件 | 用途 |
|---|---|
| `dr_rl_empirical_kl.py` | KL ambiguity set 的经验 DR-RL 类，包含 discounted value iteration 和 anchored relative value iteration。 |
| `dr_rl_empirical_chi_square.py` | chi-square 版本的经验 DR-RL 类。注意其旧半径尺度与 Lu 文中 `f_2 = 1/2 chi-square` 不同。 |
| `Reduction_DMDP_parallel.py` | 陈梓君论文中 discounted reduction 的 hard-instance 并行实验入口，默认实际调用 KL 类。 |
| `Anchored_AMDP_parallel.py` | 陈梓君论文 anchored 方法的并行入口；Lu 当前论文不需要这个算法。 |
| `dr_q_learning.py` | 历史的 distributionally robust Q-learning 实现。 |
| `sample_error_experiment.py` | 较早的实验草稿；代码中在保存前调用了 `exit()`，不建议作为正式入口。 |
| `plot.py` | 读取单个 pickle 的早期作图草稿，路径使用 Windows 反斜杠。 |
| `plot_parallel.py` | 汇总多个 `p_*.pkl` 并画 Chen 风格 log-log 图。 |
| `supplymentary.py` | 对一组写死的示例数据计算 log-log slope。 |
| `model/generative_model.py` | 抽象 generative model 与经验分布抽样基础类。 |
| `model/hard_mdp_unichain.py` | Chen 实验使用的两状态 hard MDP。 |
| `model/large_scale.py` | 历史的大规模 MDP 草稿；不是 Lu 正式 hard-instance 实验的一部分。 |
| `LEGACY_SHA256.txt` | 历史文件的 SHA-256 清单，用于检查文件内容是否被改动。 |

## 怎样查看或运行

查看算法时，建议依次读：

1. `model/hard_mdp_unichain.py`
2. `dr_rl_empirical_kl.py`
3. `Reduction_DMDP_parallel.py`
4. `plot_parallel.py`

若确实要运行旧 reduction 脚本，应先进入本文件夹，使
`from model...` 和 `from dr_rl_empirical_kl...` 能按原代码找到文件：

```bash
cd Chen
/opt/miniconda3/bin/conda run -n dr-amdp python Reduction_DMDP_parallel.py
```

旧脚本原本会把 pickle 写到 `Chen/data/...`。当前归档没有包含一套可确认来源的
Chen pickle 数据，所以 `Chen/` 里没有预先生成的数据或图片。若运行旧代码，
请先检查目标子目录是否存在；它的路径处理和异常处理不如 Lu 新实验完整。

## 与 Lu 实验不能混用的地方

- Chen 的两个主 solver 主要实现 SA-rec 风格的逐 `(s,a)` 鲁棒化；Lu 的 S-rec
  使用同一 state 内跨 action 的联合预算，算法不同。
- Chen 的 chi-square 半径约定不是 Lu 论文的
  `f_2 = 1/2 Pearson chi-square` 约定，不能直接用同一个 radius 比数值。
- Chen 图中的三条线通常对应三个 transition 参数 `p`；Lu 图中的三条线按你的
  要求对应三个 ambiguity radius。
- `Anchored_AMDP_parallel.py` 仅作历史保留；Lu 论文实验只做 reduction to
  discounted DR-MDP。
