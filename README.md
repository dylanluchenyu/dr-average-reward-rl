# DR-AMDP 实验：从哪里开始

正文用 `hard-instance/`；附录用 `large-scale/`；`Chen/` 保留原始参考代码。
不用下载数据集：我们固定一个已知 MDP，再从它抽样，检验算法能否估计真实收益。

## 运行

在仓库根目录打开终端，使用已有 conda 环境：

```bash
conda activate dr-amdp
# 正文 hard instance
python hard-instance/run.py --smoke
python hard-instance/run.py
python hard-instance/run.py --plot-only
# 附录 large scale
python large-scale/run.py --smoke
python large-scale/run.py
python large-scale/run.py --plot-only
```

每组三条命令依次是：小测试、正式实验、只重画图。正式命令会自动生成数据和八张图片。
两个 `--smoke` 都在临时目录跑完整流程并自动清理，不修改正式 data/graph。
`--plot-only` 只读取已有数据，不重新抽样或求解。
正式运行更新 `large-scale/data/`；全部计算和绘图成功后才更新 `large-scale/graph/`。
参数在 `large-scale/config.yaml`；可用 `--config 文件路径` 指定。它是 JSON 语法（也是合法 YAML），不需要 PyYAML。
依赖：Python 3.11、NumPy 1.26.4、SciPy 1.11.4、Matplotlib 3.8.4、pytest 8.3.5。

## 图片和数据在哪里

large-scale/graph/ 恰好 8 张 600-dpi PNG：SA/S × KL、fₖ、TV、Wℓ，每模型一张。
每图 30 个真实均值点，每点来自 20 次重复；同色虚线是对这些均值点的 log-log 拟合，图例标注 slope。
`large-scale/data/` 只保留以下六份文件：

- `instance.npz`：固定转移 P、奖励 R、环境 seed 及一次性奖励归一化参数。
- `truth.json`：八个 population 真值、bias、包含 oracle 误差的 gain 区间和缓存指纹。
- `raw_results.csv`：4800 次实际求解的误差、n、seed、模型半径、残差及成功状态。
- `summary_results.csv`：240 个均值点及其置信区间，是画图的直接输入。
- `samples.npz`：600 份抽样计数及 n/trial/seed；scaled_value 按原始 CSV 行序保存。
- `metadata.json`：完整配置、依赖/代码版本、运行状态和数值检查记录。

## 算法与误差，用普通话解释

固定 20 状态、30 动作，环境 seed 和抽样主 seed 都是 `20260828`。
对每个状态动作抽 n 次，得到 `P_hat=counts/n`，没有抽到的概率保留为零。
八个模型共享同一 `(n,trial)` 的 P_hat；总样本量是 `n×20×30`，不是 n。
30 个 n 是 `np.rint(np.geomspace(100,100000,30)).astype(int)`，并非插值补点。
计算 `gamma=1-1/sqrt(n)`，解 discounted 问题，用 `(1-gamma)*V_hat` 估计长期收益。
每次取 `max(abs((1-gamma)*V_hat - gain_true))`；gain_true 来自固定 P，不来自 P_hat。
例如各状态误差为 `[0.02,0.01,0.03]`，本次 error 是 **0.03**；20 次这样的 error 再平均。
所以图上 average error 就是“先取最大状态误差，再对重复实验平均”，也叫 mean ℓ∞ error。
两轴都是 log 刻度；误差若约为 `C/sqrt(n)`，线的斜率约 −1/2，即达到 ε 误差需约 ε⁻² 样本。
这只是与预测对照，不是用实验证明定理；不会删点或调参来逼出 −1/2。
奖励完整使用 `R[s,a,x]+gamma*V[x]`，不能先换成 nominal 期望再固定。
SA 逐动作优化；S 求联合预算的凸 minimax，保留随机策略，不能当成独立 SA 更新。
TV 定义为半 L1；离散距离 `1{x!=y}` 下 **Wℓ^ℓ=TV**，Wℓ 半径需取 ℓ 次方后使用。
large-scale 的 KL/fₖ 半径按固定 population 的 p_min 取 Assumption 上界的一半：SA-KL 为 -log(1-p_min)/2，SA-fₖ 为 p_min/4；S-KL/fₖ 再除以动作数。它们严格满足基本 Assumption，但不要求满足更强的 bias-span 限制。TV/Wℓ 半径固定为 0.1；全部半径不随 n/trial 改变。oracle gap ≤1e-10、Bellman residual ≤1e-9，否则报错。

## 文件用途与正文兼容性

`hard-instance/run.py` 和 `large-scale/run.py` 是两个日常入口；各自串起实验和作图。
`large-scale/garnet.py` 生成大环境；两边的 config 文件设置参数。
共享数学在 `hard-instance/dr_rl_empirical.py`；`hard_instance.py` 提供抽样；
`statistics_helpers.py` 计算统计量；作图和运行流程都在各自的 `run.py`。
正文配置、正式数据和图未改：仍在 `hard-instance/config.json`、`hard-instance/data/`、`hard-instance/graph/`。
运行 `python hard-instance/run.py` 会用当前 config 更新正文数据和图；先用 `--smoke` 检查。

注意：当前正文配置 p=0.1/0.3/0.9，旧图数据仍是 0.1/0.5/0.9；配置更改不会自动改旧图。large-scale 现有 `data/` 和 `graph/` 对应之前 KL/fₖ 半径固定为 0.01 的正式运行；要得到当前 Assumption 配置的结果，必须重新运行 `python large-scale/run.py`。
正文旧半径 0.1 在部分 KL/fₖ 组合超出论文充分条件，旧图不能直接声称在该条件下验证定理。

## 来源

正文画图参考 [Chen、Wang、Si](https://arxiv.org/abs/2505.10007)；附录借鉴 [Wang 等 §5](https://arxiv.org/abs/2301.00858)。
Wang 文中 G(20,40) 与“20 状态、30 动作”不一致，这里沿用已有 20×30，不另选环境。
本项目具体化为 Dirichlet(1) 转移、σ~U(0,1) 的 Gaussian 转移奖励（σ 为标准差），奖励整体归一化一次至 [0,1]。
这是 Garnet 扩展实验，不是完整复现；检查过 average-reward-methods、robust-AMDP、fast-robust-mdps，但未确认兼容许可，未复制其源码。
2608.06545 的 Chen 是 Yuxin Chen，不是 Zijun Chen；不能当作同一来源。新增算子按本论文定义独立实现。
旧附录输出在完成迁移校验后移除，可从 Git 提交 `7dd165b` 恢复；本次不自动提交或推送。
