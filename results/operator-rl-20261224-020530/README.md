# Experiment Results: operator-rl-20261224-020530

> 📊 **完整图解版分析**：[`analysis/analysis.md`](analysis/analysis.md)（含 9 张训练/评测/失败模式/家族拆分图表）

- **Status**: completed
- **Finished**: 2026-12-24 20:10 CST (`2026-12-24T12:10:37Z`)
- **Model**: Qwen3-4B-Instruct-2507 (`operator-base`)
- **Trainer**: verl-agent + GiGPO, single NVIDIA H20 96GB
- **Pipeline**: Agentic SFT → GiGPO RL → base/SFT/RL test evaluation → HF export

## Data splits

| split | tasks | families / difficulty |
|---|---:|---|
| train | 3072 | add, mul, relu, reduce_sum, reduce_max, softmax; easy / medium |
| dev | 192 | sigmoid, gelu, layernorm; 64 easy / 64 medium / 64 hard |
| test | 384 | fused_add_rmsnorm, matmul_bias_relu, flash_attention; all hard, unseen families |

Because test is 100% hard while dev is balanced across easy/medium/hard, test pass rates
are substantially lower than dev pass rates by design.

## RL configuration

| parameter | value |
|---|---:|
| maximum updates | 96 |
| dev evaluation frequency | every 8 steps |
| minimum updates before early stop | 24 |
| early-stop patience | 3 evaluations |
| tasks per batch | 4 |
| trajectories per task | 8 |
| max interaction steps | 8 |
| max prompt length | 10240 |
| max response length | 1024 |

The run was resumed from `global_step_64` after an earlier training attempt hit a
hard-coded 6-hour wall-clock timeout. The timeout is now configurable and defaults to
24 hours for training/SFT.

## Development evaluation

Selection priority: `correctness_passed` → `avg_speedup` → fewer actions.

| step | passed / 192 | pass rate | avg speedup (passed) | invalid attempts | actions | early stop |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 1 | 0.5% | 0.826 | 1331 | 1535 | no |
| 8 | 1 | 0.5% | 0.861 | 1079 | 1426 | no |
| 16 | 39 | 20.3% | 0.915 | 691 | 1358 | no |
| 24 | 32 | 16.7% | 0.926 | 647 | 1429 | no |
| 32 | 82 | 42.7% | 1.214 | 599 | 1276 | no |
| 40 | 24 | 12.5% | 1.088 | 1014 | 1434 | no |
| 48 | 118 | 61.5% | 1.540 | 408 | 1177 | no |
| 56 | 109 | 56.8% | 1.554 | 352 | 1201 | no |
| 64 | 115 | 59.9% | 1.647 | 250 | 1190 | no |
| 64 (resume validation) | 115 | 59.9% | 1.647 | 250 | 1190 | yes* |
| 72 | **150** | **78.1%** | 1.723 | 288 | 1078 | no |
| 80 | 9 | 4.7% | 1.749 | 1248 | 1411 | no |
| 88 | 132 | 68.8% | 1.780 | 410 | 1108 | no |
| 96 | 145 | 75.5% | 1.788 | 360 | 1104 | yes |

\* The duplicate step-64 validation row comes from the resumed run's initial validation;
it does not trigger a stop because the patience counter is only persisted at save time.

**Selected checkpoint: `global_step_72`** (150 / 192 passed, avg speedup 1.723).
Step 96 has slightly higher avg speedup (1.788) but fewer passed tasks (145), so it is
not selected under the correctness-first rule.

Training metrics also improved steadily: mean episode reward rose from `-0.263` at
step 1 to `1.506` at step 96, while mean response length dropped from ~296 tokens to
~50 tokens and invalid attempts generally fell.

## Test evaluation (384 hard unseen-family tasks)

| model | compile passed | correctness passed | pass rate | avg speedup (passed) | test_score | avg tool calls | invalid attempts |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 13 / 384 | 0 / 384 | 0.0% | – | -1.1439 | 7.95 | 1131 |
| SFT | 22 / 384 | 0 / 384 | 0.0% | – | -1.1288 | 7.94 | 2884 |
| RL (`global_step_72`) | **128 / 384** | **101 / 384** | **26.3%** | **1.772x** | **-0.5819** | **6.23** | 1810 |

Speedup distribution across the 101 successful RL test tasks:

- min: 1.555x
- median: 1.795x
- mean: 1.772x
- P90: 1.939x
- max: 2.044x
- all 101 successful tasks exceeded 1.2x speedup

Failure breakdown for RL on test:

- not compiled / compile failed: 256 / 384 (66.7%)
- compiled but correctness failed: 27 / 384 (7.0%)
- compiled and correct: 101 / 384 (26.3%)

Among the 128 tasks that compiled, 78.9% also passed correctness. The main remaining
bottleneck on hard unseen operators is getting generated code to compile.

## GiGPO grouping diagnostics

From the resumed training segment (`train-retry-3`):

- train batches: 31
- total steps: 5091
- matched steps: 4984 (step match rate 97.9%)
- pair collision rate: 24.5%
- all batches had at least one group of size ≥ 2; max group size 19
- monitor warning: collision rate below 0.3 — anchors may be slightly fine-grained or
  trajectories per task may benefit from increasing

## Takeaways

1. Agentic SFT alone did not produce test successes (0/384), although it nearly doubled
   compile-pass count versus base (22 vs 13).
2. GiGPO RL produced a clear jump: 26.3% test pass rate and 1.772x mean speedup on solved
   hard unseen tasks, with fewer tool calls than base/SFT. However, the gain is highly
   concentrated: 100 of the 101 successes are `fused_add_rmsnorm` (78.1% pass rate),
   while `matmul_bias_relu` has 1/128 and `flash_attention` has 0/128.
3. Most test failures are still compile failures, so future work should focus on
   compile-error recovery, hard-task training coverage, and potentially more rollouts per
   task or coarser GiGPO anchors.
4. One late dev checkpoint (step 80) showed a sharp temporary regression (9/192), then
   recovered at step 88/96. This motivates multi-seed evaluation or smoothed checkpoint
   selection for future runs.

## Files

- `summary.json`: machine-readable summary of key metrics
- `dev-history.csv`: full development-selection history
- `test-results.csv`: base / SFT / RL test comparison
- Pipeline artifacts (not committed): `outputs/runs/operator-rl-20261224-020530/`
- Exported merged model (not committed): `export/model` under that run directory
