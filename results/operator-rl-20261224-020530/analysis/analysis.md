# Operator Agentic RL 完整实验分析

- **Run**：`operator-rl-20261224-020530`
- **状态**：completed
- **模型**：Qwen3-4B-Instruct-2507 (`operator-base`)
- **方法**：Agentic SFT → GiGPO RL → 独立 Test 评测 → HF 导出
- **硬件**：单卡 NVIDIA H20 96GB（训练/评测）
- **分析环境**：无卡 CPU 模式，基于已落盘日志与轨迹离线统计

## 1. 执行摘要

| 指标 | Base | SFT | RL (step 72) |
|---|---:|---:|---:|
| Test 正确通过 | 0 / 384 | 0 / 384 | **101 / 384** |
| Test 通过率 | 0.0% | 0.0% | **26.3%** |
| Test 编译通过 | 13 / 384 | 22 / 384 | **128 / 384** |
| Test 通过任务平均 speedup | – | – | **1.772x** |
| Test avg steps / task | 7.98 | 7.99 | **6.89** |
| Test avg invalid attempts / task | 2.95 | 7.51 | **4.71** |

结论：Base 和 SFT 在 384 道 hard/未见家族测试任务上均为 **0%** 通过；GiGPO RL（`global_step_72`）将正确通过率提升到 **26.3%**，通过任务平均加速 **1.772x**，同时平均交互步数从 7.98 降到 6.89。

## 2. 实验设置与数据划分

### 2.1 两阶段训练配置

- Agentic SFT：多轮工具轨迹冷启动，训练 2 epochs，最大序列长度 4096，开启 gradient checkpointing / bf16。
- GiGPO RL：4 任务/批 × 8 轨迹/任务，最多 96 updates，每 8 step 在 192 道 dev 任务上评估，最少 24 updates 后 patience=3 早停，单任务最多 8 个交互 step。
- 评测协议：dev 仅用于选模；test 使用未见算子家族，不参与训练和选模。Test 全部为 hard 难度。
- 导出：从最佳 checkpoint 合并 FSDP 权重为 HuggingFace 模型（约 8.3 GB）。

### 2.2 数据集统计

| split | 任务数 | 难度分布 | 说明 |
|---|---:|---|---|
| train | 3072 | easy=1536, medium=1536 | 家族：add(512), mul(512), reduce_max(512), reduce_sum(512), relu(512), softmax(512) |
| dev | 192 | easy=64, medium=64, hard=64 | sigmoid / gelu / layernorm |
| test | 384 | all hard | fused_add_rmsnorm / matmul_bias_relu / flash_attention（未见家族） |

Dev 集难度均衡，而 Test 全是 hard 未见家族，这解释了 dev 与 test 通过率之间的明显差距。

## 3. 流水线与资源消耗

![pipeline stage durations](figures/stage_durations.png)

| 阶段 | 耗时 |
|---|---:|
| preflight | 0.1 min |
| sft | 121.8 min |
| train | 112.1 min |
| eval-base | 36.9 min |
| eval-sft | 57.9 min |
| eval-trained | 20.3 min |
| export | 0.7 min |

训练期间曾在旧超时限制（6 小时）处中断，修复为可配置默认 24 小时后从 `global_step_64` 续训，并保留 dev 选模历史与最佳 checkpoint，最终完成到 step 96。

## 4. 训练过程分析

![training curves](figures/training_curves.png)

### 4.1 关键训练指标

| step | episode reward | response length | pg_loss | grad_norm | entropy_loss | throughput |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.263 | 295.8 | -0.217 | 2.91 | 0.189 | 1185 |
| 8 | 0.153 | 171.2 | -0.280 | 0.52 | 0.245 | 175 |
| 16 | 0.138 | 162.4 | -0.204 | 0.22 | 0.276 | 319 |
| 24 | 0.083 | 135.3 | -0.315 | 0.22 | 0.289 | 369 |
| 32 | 0.385 | 86.4 | -0.255 | 0.26 | 0.374 | 324 |
| 40 | 0.686 | 85.0 | -0.182 | 0.32 | 0.329 | 235 |
| 48 | 0.860 | 82.9 | -0.271 | 0.33 | 0.474 | 322 |
| 56 | 1.090 | 68.8 | -0.182 | 0.23 | 0.493 | 259 |
| 64 | 0.977 | 83.4 | -0.251 | 0.27 | 0.466 | 314 |
| 72 | 1.243 | 50.8 | -0.093 | 0.35 | 0.328 | 267 |
| 80 | 1.336 | 70.5 | -0.091 | 0.14 | 0.216 | 192 |
| 88 | 1.434 | 62.5 | -0.000 | 0.06 | 0.191 | 262 |
| 96 | 1.506 | 49.9 | 0.000 | 0.03 | 0.211 | 250 |

观察：
1. 平均 episode reward 从 step 1 的 -0.263 上升到 step 96 的 1.506，训练信号持续正向。
2. 平均 response 长度从 295.8 降到 49.9 token，说明策略学会更快结束有效交互、减少冗长输出。
3. 后期 `pg_loss`/`grad_norm` 接近 0，但仍是可保存的有效策略；最终选模依据 dev 指标而不是训练 loss。

## 5. Dev 选模与训练稳定性

![dev progress](figures/dev_progress.png)

![dev efficiency](figures/dev_efficiency.png)

| step | passed / 192 | pass rate | avg speedup | invalid attempts | actions | stale | early stop |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 1 / 192 | 0.5% | 0.826 | 1331 | 1535 | 0 | no |
| 8 | 1 / 192 | 0.5% | 0.861 | 1079 | 1426 | 1 | no |
| 16 | 39 / 192 | 20.3% | 0.915 | 691 | 1358 | 0 | no |
| 24 | 32 / 192 | 16.7% | 0.926 | 647 | 1429 | 1 | no |
| 32 | 82 / 192 | 42.7% | 1.214 | 599 | 1276 | 0 | no |
| 40 | 24 / 192 | 12.5% | 1.088 | 1014 | 1434 | 1 | no |
| 48 | 118 / 192 | 61.5% | 1.540 | 408 | 1177 | 0 | no |
| 56 | 109 / 192 | 56.8% | 1.554 | 352 | 1201 | 1 | no |
| 64 | 115 / 192 | 59.9% | 1.647 | 250 | 1190 | 2 | no |
| 72 **← best** | 150 / 192 | 78.1% | 1.723 | 288 | 1078 | 0 | no |
| 80 | 9 / 192 | 4.7% | 1.749 | 1248 | 1411 | 1 | no |
| 88 | 132 / 192 | 68.8% | 1.780 | 410 | 1108 | 2 | no |
| 96 | 145 / 192 | 75.5% | 1.788 | 360 | 1104 | 3 | yes |

关键发现：
- 最佳 checkpoint 为 **`global_step_72`**：150/192 通过，平均 speedup 1.723x，invalid attempts 288。
- step 80 出现一次明显回落（9/192，invalid attempts 1248），但 step 88/96 恢复到 132/192 和 145/192，说明是单次 checkpoint 波动。
- 选择规则为“通过数优先 → 平均 speedup → 更少动作数”，因此 step 96 虽然 speedup 更高但通过数较少，仍选择 step 72。

## 6. Test 集对比结果

![test comparison](figures/test_comparison.png)

| 模型 | Compile 通过 | Correctness 通过 | 通过率 | 平均 speedup（通过任务） | test_score | 平均 tool calls | 平均 steps | 平均 invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 13 / 384 (3.4%) | 0 / 384 | 0.0% | – | -1.1439 | 7.95 | 7.98 | 2.95 |
| SFT | 22 / 384 (5.7%) | 0 / 384 | 0.0% | – | -1.1288 | 7.94 | 7.99 | 7.51 |
| RL (step 72) | 128 / 384 (33.3%) | 101 / 384 | 26.3% | 1.772x | -0.5819 | 6.23 | 6.89 | 4.71 |

分析：
- Base 仅编译通过 13 题且无正确解；SFT 把编译通过提升到 22 题，但仍未形成正确、可测速的完整方案。
- RL 将编译通过提升到 128 题，正确通过 101 题；编译通过的任务中约 78.9% 同时正确。
- RL 平均交互步数 6.89 低于 Base/SFT 的 7.98/7.99，策略更果断。
- RL 的 episode 终止模式中 finished 占 65.4%（Base 12, SFT 18 题），说明模型学会了主动 finish，而非耗尽 step limit。

## 7. 未见算子家族拆分

![family breakdown](figures/test_family_breakdown.png)

| family | tasks | compile pass | correctness pass | pass rate | avg speedup (solved) |
|---|---:|---:|---:|---:|---:|
| fused_add_rmsnorm | 128 | 127 | 100 | 78.1% | 1.773x |
| matmul_bias_relu | 128 | 1 | 1 | 0.8% | 1.753x |
| flash_attention | 128 | 0 | 0 | 0.0% | 0.000x |

按家族拆分可以看出 RL 的提升高度集中在 `fused_add_rmsnorm`（编译 127/128、正确 100/128，通过率 78.1%），而 `matmul_bias_relu` 只有 1/128 通过、`flash_attention` 为 0/128。这说明模型已经较好地掌握了 `fused_add_rmsnorm` 的写法与优化模式，但对另外两个未见 hard 家族的编译与实现能力仍很弱，跨家族泛化不均衡是当前结果的主要限制之一。

## 8. 成功任务的加速比分析

![speedup analysis](figures/speedup_analysis.png)

- 成功任务数：101
- 最小 speedup：1.555x，P50：1.795x，均值：1.772x，P90：1.939x，最大：2.044x
- 所有成功任务的 speedup 均超过 1.2x（达到环境定义的 faster 档位），说明 RL 学到的是实质性能优化，而不是仅让代码“能跑”。

## 9. 失败模式分析

![failure breakdown](figures/failure_breakdown.png)

RL 在 384 道 test 任务上的结果拆分：
- 编译失败：256 题（66.7%）
- 编译通过但正确性失败：27 题（7.0%）
- 编译且正确：101 题（26.3%）

在 27 道“编译过但对拍不过”的任务中，误差档位分布为：small=27, medium=0, large=0。其中大量是 small 误差，说明不少失败只差少量数值细节修正，是后续针对性训练/奖励塑形的高价值目标。

## 10. GiGPO 分组机制诊断

![GiGPO diagnostics](figures/gigpo_diagnostics.png)

| split | batches | total steps | matched steps | step match rate | pair collision rate | max group |
|---|---:|---:|---:|---:|---:|---:|
| train | 31 | 5091 | 4984 | 97.9% | 24.5% | 19 |
| dev | 4 | 4787 | 3286 | 68.6% | 18.5% | 3 |

Train step 匹配率为 97.9%，pairwise collision rate 为 24.5%，低于监控建议值 30%。所有 batch 都存在 size ≥ 2 的组，说明 step-level 分组确实在工作，但 anchor 粒度略细；适当增加每条任务的 rollout 数或更粗的 anchor 桶可进一步增强 GiGPO 信号。

## 11. 结论与后续建议

### 结论

1. **RL 相对 Base/SFT 有明确提升，但收益高度集中于单一未见家族**：Test 总通过率 0% → 26.3%，编译通过率 3.4%/5.7% → 33.3%，通过任务平均加速 1.772x；其中 100/101 个成功任务来自 `fused_add_rmsnorm`，`matmul_bias_relu` 仅 1 个，`flash_attention` 为 0。
2. **训练信号健康**：episode reward 稳定上升，response 长度与无效交互下降，策略学会主动 finish。
3. **Test 难点集中在编译**：66.7% 的失败是编译失败；编译通过后 78.9% 能通过对拍。
4. **数值细节仍有优化空间**：27 道编译通过但失败的任务全部或大部分为 small 误差档位，适合做针对性训练。
5. **GiGPO 分组有效但偏细**：step 匹配率 97.9%，collision rate 24.5%，仍有提升空间。

### 后续建议

- **强化编译与跨家族泛化**：针对 `matmul_bias_relu`、`flash_attention` 增加 hard 算子编译失败修复轨迹、编译错误反馈重试奖励与家族均衡课程学习，避免只在单一家族上取得高通过率。
- **数值误差修复**：针对 small 误差增加对拍反馈利用、误差档位奖励塑形与迭代修正轨迹。
- **增强 GiGPO 信号**：提高 trajectories_per_task，或调整 anchor 粒度，使 collision rate 达到 0.3~0.5。
- **稳定性**：多 seed 训练并对 dev 选模使用滑动平均/多 checkpoint 复核，避免 step 80 类型的单点波动。
- **下一步评测**：在真实 CANN/Ascend 工具服务上复核模拟器中学到的优化策略，并做消融实验（去失败步截断、去 step-level 优势等）。

## 12. 产物与复现

本分析在无卡 CPU 模式下完成，所有统计均来自已保存的训练/评估日志与轨迹。

- 原始运行目录：`outputs/runs/operator-rl-20261224-020530/`
- 流水线汇总：`summary.json`, `SUMMARY.md`
- 训练配置与指标：`train-retry-3/experiment/training-metrics.jsonl`, `development-selection.json`
- Test 轨迹：`eval-base|eval-sft|eval-trained/experiment/episodes/*.jsonl`
- 导出模型：`export/model/`（约 8.3 GB）
- 图表目录：`figures/*.png`
