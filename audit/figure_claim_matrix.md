# 16 张投稿图的证据与表述矩阵

共同指标：每个 trial 先计算 `max_s |(1-gamma_n)Vhat_gamma(s)-g*|`，再对 trials 求 mean。它是 total gain-estimation error，不是 policy error 或纯 statistical error。现有图没有 CI；hard 的虚线只由 `n>=1000` 拟合却延伸到 `n=10`。

| 图 | 数值上实际验证 | 可支持的最强结论 | 必须收缩/披露 | 建议位置 |
|---|---|---|---|---|
| `hard-instance/sa_kl.png` | 三个固定 p、SA-KL；slopes `-0.4731,-0.4926,-0.4955`；raw/truth/scaled 全量通过 | total error 在 fitted range 呈约 `n^-1/2` 下降 | 非统计项隔离、非高概率常数、非 policy；小 n 虚线为外推 | **正文** |
| `hard-instance/s_kl.png` | shared KL budget、独立 action rows；slopes `-0.4840,-0.4987,-0.5072` | 同上，并证明生产 S-KL routing 在该 family 工作 | p=.1,.9 不满足 Theorem 4 强 radius；population SA=S 只因 action symmetry | **正文** |
| `hard-instance/sa_fk.png` | f2/SA；slopes `-0.4726,-0.4925,-0.4955` | 当前 k=2 的 total-error trend | 不代表一般 k；非 theorem constant verification | **正文** |
| `hard-instance/s_fk.png` | f2/shared budget；slopes `-0.4835,-0.4988,-0.5074` | 当前 k=2 S-rec routing 和 total trend | p=.1,.9 不满足 Theorem 4 强 radius；不代表一般 k | **正文** |
| `hard-instance/sa_tv.png` | TV/SA；slopes `-0.4752,-0.4926,-0.4975`；p=.1 truth `g*=0,Span=5` | 含一个可非 irreducible adversarial optimizer 的二状态诊断 | 不是 Appendix F tightness；span 5 非 `1/delta=10` tight | **正文** |
| `hard-instance/s_tv.png` | TV/shared `A*delta`；slopes `-0.4777,-0.4968,-0.5053` | S-TV empirical action-row coupling 下的 total trend | 不能从 population 相同推出一般 SA/S 等价 | **正文** |
| `hard-instance/sa_wasserstein.png` | W2/SA；slopes `-0.4689,-0.4934,-0.4980`；p=.1 truth `g*=.45,Span=5` | unit discrete metric 下 W2 route 的 total trend | `ell=2,d=1,delta=.1` 等价 effective TV `.01`；非一般 geometry | **正文** |
| `hard-instance/s_wasserstein.png` | W2/shared effective budget；slopes `-0.4777,-0.5010,-0.5048` | 当前 special metric 的 S-W2 total trend | 同上；W/TV 共核心不扩张证据范围 | **正文** |
| `large-scale/sa_kl.png` | 一个固定 Garnet、20 sampling trials；slope `-0.5275`, R2 `.9981`；全量 data+分层数值候选通过 | 条件于该固定 MDP 的平滑 total-error decay | radius `3.2749e-6`；Theorem 4 fail；所有 n 未达 Theorem 2 premise；非跨环境 | **附录** |
| `large-scale/s_kl.png` | 同一 Garnet，S-KL；slope `-0.5281`, R2 `.9981` | 同上 | radius `1.0916e-7` 与 SA 不同；差异不能全归 rectangularity；Theorem 4/sample premise fail | **附录** |
| `large-scale/sa_fk.png` | f2/SA；slope `-0.5277`, R2 `.9981` | 当前 k=2 的 conditional total trend | radius `1.6374e-6`；Theorem 4/sample premise fail；非一般 k | **附录** |
| `large-scale/s_fk.png` | f2/S；slope `-0.5280`, R2 `.9981` | 当前 k=2 shared-budget conditional trend | radius `5.4581e-8` 与 SA 不同；Theorem 4/sample premise fail | **附录** |
| `large-scale/sa_tv.png` | TV/SA；slope `-0.5286`, R2 `.9967` | 固定 Garnet 上的 conditional total trend | 无 CI；sample premise fail；20 trials 不是 20 environments | **附录** |
| `large-scale/s_tv.png` | TV/S；slope `-0.4832`, R2 `.9985` | S-TV conditional total trend | 95% bootstrap slope CI `[-.4890,-.4770]` 不含 `-.5`；不要声称 exponent 精确 `-.5` | **附录** |
| `large-scale/sa_wasserstein.png` | W2/SA；slope `-0.5267`, R2 `.9979` | unit discrete metric 下 conditional total trend | effective TV `.01`；非一般 geometry；sample premise fail | **附录** |
| `large-scale/s_wasserstein.png` | W2/S；slope `-0.5484`, R2 `.9953` | 当前 special metric 的 conditional total trend | 95% bootstrap slope CI `[-.5586,-.5375]` 不含 `-.5`；truth 通过 empirical envelope；非一般 geometry | **附录** |

## 所有 caption 都应包含的最小信息

- `n` 是每个 state-action row 的样本数，总 transitions 为 `n*S*A`。
- `gamma_n=1-n^{-1/2}`，纵轴是 total scaled-value/gain error。
- 点是固定 nominal MDP 条件下的 trial mean；八模型共享同一 empirical kernel。
- hard 30 trials，large 20 trials；均不是随机环境 repetitions。
- fit 的实际 n 范围；CI 或标准误的构造；W2 的 metric/order/effective TV radius。
