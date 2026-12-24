[**🇨🇳 中文**](README.md) | [**💬 Issues**](https://github.com/laowangshini/operator-agentic-rl/issues) | [**⭐ Star**](https://github.com/laowangshini/operator-agentic-rl)

<div align="center">
  <h1>🤖 Operator Agentic RL</h1>
  <p><b>基于 GiGPO 的 Ascend C 算子优化智能体：两阶段 Agentic SFT + 多轮工具调用强化学习</b></p>
</div>

-----------------

# Operator Agentic RL: Training Operator-Optimization Agent with GiGPO

[![Github Stars](https://img.shields.io/github/stars/laowangshini/operator-agentic-rl?color=yellow)](https://github.com/laowangshini/operator-agentic-rl/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/laowangshini/operator-agentic-rl?color=blue)](https://github.com/laowangshini/operator-agentic-rl/forks)
[![GitHub issues](https://img.shields.io/github/issues/laowangshini/operator-agentic-rl.svg)](https://github.com/laowangshini/operator-agentic-rl/issues)
[![License Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12-green.svg)](requirements-gpu.txt)
[![Framework](https://img.shields.io/badge/Framework-verl--agent-orange)](https://github.com/langfengQ/verl-agent)
[![Method](https://img.shields.io/badge/Method-GiGPO-red)](https://arxiv.org/abs/2505.10978)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/laowangshini/operator-agentic-rl/issues)

## 📖 Introduction

**Operator Agentic RL** 是一个面向 Ascend C 算子优化的多轮工具调用智能体训练框架。它把算子开发的长链路：

> **写代码 → 编译 → 对拍 → 测速 → 改版 → 结束**

封装成有状态工具环境，模型在环境中通过多轮交互学习算子实现与性能优化。

项目采用两阶段训练：

1. **Agentic SFT 冷启动**：用多轮工具轨迹教会模型 Ascend C 写法、JSON 工具格式、编译/对拍反馈理解与五工具调用顺序；
2. **GiGPO 强化学习**：同一任务采样多条轨迹，在轨迹层和步骤层同时计算相对优势，让模型在真实环境反馈中优化多轮决策、停止时机与加速比。

整体框架：

<img src="results/figures/operator_agentic_rl_pipeline.png" width="920" alt="Operator Agentic RL overall pipeline" />

核心特点：

- **🧩 显式 Harness**：`harness/operator_harness.py` 统一管理上下文、动作解析、工具调用、Observation 回写和失败步标记；
- **🛠️ 五工具强顺序状态机**：`write_code → compile → check_correctness → benchmark → finish`，跳步直接返回错误；
- **🔌 本地模拟 / 远程工具解耦**：`SimulatedBackend` 可在 CPU 上跑通完整链路，`HttpToolBackend` 可接昇腾黑盒工具服务；
- **🎯 粗粒度状态归因**：用「难度 / 编译 / 对拍 / 性能 / 轮次」五维可见状态标签生成 Anchor，做 GiGPO 步骤级比较，并监控 pairwise 碰撞率；
- **🧠 失败步信用分配**：检测编译/对拍失败与非法动作，负结果轨迹在失败步后截断 token 梯度，并对失败前负优势做单侧归零；
- **📊 完整评测闭环**：开发集选模、独立未见家族测试、按家族/难度拆分、SFT/GRPO/GiGPO 对照实验。

> 💡 说明：仓库默认的编译/对拍/测速是本地确定性模拟器，任务按公开算子家族在本地生成，方便在 CPU 上学习、调试和验证训练闭环。接真实 Ascend C 编译器与 NPU 时保持五工具协议不动，替换 `tool_backend.py` 即可。

## 🔥 News

- **[2026/12]** 完成首次 Agentic SFT → GiGPO RL 端到端实验：在 384 道 hard 未见算子家族测试任务上，RL 通过率从 Base/SFT 的 0% 提升到 **26.3%**，通过任务平均加速 **1.772x**（[完整结果](results/operator-rl-20261224-020530/README.md)）。
- **[2026/12]** 开源初版：支持 Agentic SFT → GiGPO 两阶段训练、显式 Harness、模拟/HTTP 工具后端、失败步信用分配、开发集早停选模与算子家族 held-out 评测。
- **[Roadmap]** 接入真实 CANN Bench Season2 任务转换器与 Ascend NPU 工具服务，补充完整 CANN Bench HAP 评分映射。

## ✨ Features

- **两阶段训练流水线**
  - `run.py sft`：多轮 SFT 冷启动，FSDP2 训练，只在 assistant 消息上计算 loss；
  - `run.py train`：verl-agent + 原生 GiGPO 多轮 RL；
  - `run.py evaluate`：冻结检查点的独立测试；
  - `run.py export`：FSDP 检查点合并导出为 HuggingFace 推理权重。
- **五工具算子环境**
  - `write_code`：版本号递增，自动作废旧编译/对拍/测速结果；
  - `compile`：静态检查 + 错误日志截断；
  - `check_correctness`：隐藏用例对拍，只返回误差档位；
  - `benchmark`：仅对拍通过后可测速，返回相对参考实现加速比；
  - `finish`：按历史最好版本结算，避免后写坏代码覆盖好版本。
- **防作弊硬规则**
  - 禁止调用同名 `aclnn` 内置算子；
  - 禁止缓存输出、读取参考实现源码、访问外部文件；
  - 隐藏用例只在主机侧判分，不进入模型 Observation；
  - 同代码结果幂等，非法动作不中断 rollout。
- **GiGPO 步骤级对比**
  - Anchor：`(难度档, 编译状态, 对拍状态, 性能档位, 轮次桶)`；
  - 轮次桶：`1-3 / 4-6 / 7+`；
  - 监控 pairwise 碰撞率，低于 0.3 时提示标签过细或轨迹数不足；
  - 配置开关控制失败步梯度截断与负优势单侧归零。
- **评测与选模**
  - 开发集每 8 步评价：对拍通过数 → 平均加速比 → 平均行动数；
  - 至少 24 步后连续 3 次未提升早停；
  - 测试集使用未见算子家族，不参与选模与训练。

## 🚀 Quick Start

### 1. 克隆仓库

```bash
git clone https://github.com/laowangshini/operator-agentic-rl.git
cd operator-agentic-rl
```

### 2. CPU 快速验证

只需要 Python 3.12 标准库：

```bash
# 生成算子任务数据（本地生成，不提交到仓库）
python3 environment/prepare_data.py --output data/operator-v3

# 生成 Agentic SFT 种子轨迹
python3 scripts/prepare_sft_data.py --data data/operator-v3 --output data/operator-sft

# 环境不变量验收：五工具顺序、隐藏用例隔离、幂等、反作弊、奖励分档等
python3 environment/run_environment.py --verify --output outputs/environment-check.json

# 单题参考路径 / 交互式体验
python3 environment/run_environment.py --case 0 --output outputs/reference-task.json
python3 environment/run_environment.py --interactive --case 0 --output outputs/my-task.json
```

### 3. GPU 环境准备

要求：Linux + Python 3.12 + NVIDIA GPU + CUDA 12.8。

```bash
bash scripts/setup_gigpo.sh --plan
bash scripts/setup_gigpo.sh --install
bash scripts/setup_gigpo.sh --check
~/autodl-tmp/envs/operator-gigpo/bin/python scripts/check_gigpo.py --gpu

# 下载固定版本底模 Qwen3-4B-Instruct-2507
python3 scripts/download_models.py operator --source modelscope --output models/operator-base
```

### 4. 两阶段训练与评测

```bash
PY=~/autodl-tmp/envs/operator-gigpo/bin/python
BASE=models/operator-base

# 阶段一：Agentic SFT 冷启动
python3 run.py sft --python "$PY" --model "$BASE" \
  --output outputs/my-operator-sft --execute

# 阶段二：GiGPO RL
python3 run.py train --python "$PY" --model outputs/my-operator-sft/sft/model \
  --output outputs/my-operator --execute

# 独立测试：底模 / SFT / 训练后检查点
python3 run.py evaluate --python "$PY" --model "$BASE" --split test \
  --output outputs/my-operator-base-test --execute
python3 run.py evaluate --python "$PY" --model outputs/my-operator-sft/sft/model --split test \
  --output outputs/my-operator-sft-test --execute
python3 run.py evaluate --python "$PY" --model "$BASE" \
  --checkpoint outputs/my-operator/experiment/global_step_16 --split test \
  --output outputs/my-operator-trained-test --execute

# 导出 HF 推理权重
python3 run.py export --python "$PY" \
  --checkpoint outputs/my-operator/experiment/global_step_16 \
  --output outputs/my-operator-export --execute
```

所有运行产物都写入 `outputs/`（已加入 `.gitignore`，不提交到仓库）。

## 🗂️ Dataset

仓库不提交生成数据，`data/` 仅保留说明 [`data/README.md`](data/README.md)。生成后的默认结构：

```text
data/
├── operator-v3/      # 3,072 train / 192 dev / 384 test 算子任务
└── operator-sft/     # 3,072 train / 192 dev 多轮 SFT 种子轨迹
```

当前参考实现的算子家族按 train / dev / test 零重叠切分：

| split | 任务数 | 算子家族 | 难度 |
| --- | ---: | --- | --- |
| train | 3072 | add、mul、relu、reduce_sum、reduce_max、softmax | easy / medium |
| dev | 192 | sigmoid、gelu、layernorm | easy / medium / hard |
| test | 384 | fused_add_rmsnorm、matmul_bias_relu、flash_attention | hard（未见家族） |

说明：

- 这是按 CANN Bench / ops-math 风格本地构造的参考任务集，**不是 CANN Bench 官方原始数据**；
- 每条任务包含公开 `spec` 与隐藏 `oracle`（隐藏测试用例、参考实现占位、baseline factor）；
- 接真实 CANN Bench 时，将 `tasks/levelN/<operator>/` 的 `proto.yaml`、`desc.md`、`cases.yaml`、`golden.py` 转为同样的 `{task_id, split, spec, oracle}` 结构即可。

## 🧠 Method

### 工具与状态机

| 工具 | 参数 | 作用 |
| --- | --- | --- |
| `write_code` | `code` | 提交一版代码，版本 +1，旧结果作废 |
| `compile` | — | 编译当前版本，返回通过/失败与截断错误日志 |
| `check_correctness` | — | 与隐藏参考实现对拍，返回通过/误差档位 |
| `benchmark` | — | 测速并返回相对参考实现加速比 |
| `finish` | — | 用当前最好版本结算连续奖励 |

### 连续奖励

```text
编译不过:                        -1.0
编译过、对拍不过:                 -0.5 + 误差小分（small=0.3 / medium=0.15 / large=0）
对拍通过:                         1.0 + log(加速比)
未测速但对拍通过:                 按加速比 0.5 保守结算
再扣:                             0.02 × 步数
非法动作惩罚:                     每次 -0.1（配置开启）
```

### GiGPO 与失败步信用分配

- 轨迹层：同任务 8 条轨迹做 episode 相对优势；
- 步骤层：按五维可见状态 Anchor 分组，同组做步骤级相对优势；
- 联合优势：`A = A_episode + 1.0 × A_step`；
- 失败步信用分配：负结果轨迹中，失败步后 token 梯度截断，失败前负优势单侧归零；
- 碰撞率：同一任务组内随机两步 Anchor 相同的 pairwise 概率，低于 0.3 时提示标签过细。

## 🧪 工程化实验与进度管理

仓库提供 `scripts/experiment_pipeline.py`，把“环境自检 → SFT → GiGPO RL → 测试评测 → 导出”串成可恢复、可审计的实验流水线：

```bash
python3 scripts/experiment_pipeline.py --help

# 正式运行：自动创建 outputs/runs/<run-name>/，不覆盖历史 run
python3 scripts/experiment_pipeline.py --run-name operator-rl-v1 \
  --python /root/autodl-tmp/envs/operator-gigpo/bin/python \
  --model /root/autodl-tmp/models/operator-base \
  --outputs outputs --execute
```

每次运行会自动保存：

- `metadata.json`：git commit / diff / 分支、配置与数据 SHA-256、模型文件指纹、pip freeze、GPU/CPU/磁盘信息；
- `pipeline-state.json`：每个阶段的运行状态、PID、命令、日志路径、耗时；
- `logs/`：每个阶段的完整日志和 `gpu-<stage>.jsonl`（GPU 利用率、显存、功耗采样）；
- `summary.json` / `SUMMARY.md`：全流程指标汇总；
- `snapshots/`：源码归档与工作区 diff，保证实验可复现；
- `outputs/experiment-registry.jsonl`：所有运行 append-only 记录。

中断后可使用相同 `--run-name --resume` 跳过已完成阶段；RL 续训可通过 `--resume-checkpoint <global_step>` 传入检查点，旧尝试目录会自动保留为 `*-retry-N`。

GPU 配置已针对单卡 H20 96GB 调整：`gpu_memory_utilization=0.30`、`max_num_batched_tokens=16384`、`max_num_seqs=48`，兼顾训练 rollout 和 192/384 题开发/测试评测的并发。

## 🧱 Project Structure

```text
operator-agentic-rl/
├── README.md
├── LICENSE
├── data/README.md                     # 数据生成说明（不提交生成数据）
├── configs/
│   ├── operator.yaml                  # GiGPO RL 训练配置
│   └── operator_sft.yaml              # Agentic SFT 配置
├── environment/
│   ├── operator_env.py                # 五工具状态机、可见状态标签、连续奖励
│   ├── tool_backend.py                # 本地模拟 / HTTP 工具服务后端
│   ├── prepare_data.py                # 算子任务生成
│   ├── verify_environment.py          # 环境不变量验收
│   └── run_environment.py             # 交互运行 / 验收入口
├── harness/
│   └── operator_harness.py            # 显式 Agent Harness
├── training/
│   ├── run_experiment.py              # GiGPO 训练/评测启动
│   ├── native_adapter.py              # verl-agent 环境适配与碰撞率统计
│   ├── operator_monitor.py            # 开发集选模与早停
│   ├── dataset_compat.py              # datasets/fsspec 兼容修复
│   └── sampling_compat.py             # vLLM 采样缓存修复
├── scripts/
│   ├── setup_gigpo.sh                 # GPU 环境安装
│   ├── check_gigpo.py                 # 环境自检
│   ├── download_models.py             # 模型下载
│   ├── prepare_sft_data.py            # SFT 种子轨迹生成
│   ├── run_tool_service.py            # 本地 HTTP 工具服务
│   └── models.required.json           # 锁定底模版本
├── reference/verl-agent/              # 固定版本 verl-agent（含 GiGPO 与失败步修正）
└── results/figures/operator_agentic_rl_pipeline.png
```

## 🔄 Workflow

```text
Qwen3-4B-Instruct-2507
        │
        ▼
Agentic SFT（3,072 train / 192 dev 多轮种子轨迹，只对 assistant 计算 loss）
        │
        ▼
GiGPO RL（4 任务/批 × 8 轨迹/任务，五工具多轮 rollout）
        │
        ├── 轨迹级优势 A_episode
        ├── 步骤级优势 A_step（五维粗粒度 Anchor）
        └── 失败步信用分配（梯度截断 + 负优势单侧归零）
        │
        ▼
开发集选模（对拍通过数 → 平均加速比 → 平均行动数）
        │
        ▼
冻结检查点 → 未见算子家族 Test 评测 → HF 模型导出
```

## 🧪 Evaluation

- 开发集：每 8 步在 192 道 dev 任务上温度 0 评价，根据对拍通过数、平均加速比、平均行动数选模；
- 早停：至少 24 步后，连续 3 次对拍通过数未提升即停止；
- 测试集：仅用于冻结检查点后的最终评测，使用未见算子家族，不参与训练和选模；
- 指标：对拍通过率、通过题平均加速比、平均行动数、无效动作数、按家族/难度拆分；
- 建议对比：底模、Agentic SFT、SFT + GRPO、SFT + GiGPO，以及去失败步截断消融。

## 📈 Experiment Results

已完成一次完整流水线实验（`operator-rl-20261224-020530`，单卡 H20 96GB）：
Agentic SFT → GiGPO RL（96 updates，4 任务/批 × 8 轨迹/任务）→ 独立测试 → HF 导出。

### Dev 选模结果

| step | dev 通过数 | 通过率 | 通过任务平均 speedup | invalid attempts |
|---:|---:|---:|---:|---:|
| 48 | 118 / 192 | 61.5% | 1.540x | 408 |
| 64 | 115 / 192 | 59.9% | 1.647x | 250 |
| **72** | **150 / 192** | **78.1%** | 1.723x | 288 |
| 88 | 132 / 192 | 68.8% | 1.780x | 410 |
| 96 | 145 / 192 | 75.5% | 1.788x | 360 |

按“通过数优先”的选择规则，最终选用 **`global_step_72`**。

### Test 对比结果（384 道 hard 未见算子家族任务）

| 模型 | Compile 通过 | Correctness 通过 | 通过率 | 通过任务平均 speedup | 平均工具调用 |
|---|---:|---:|---:|---:|---:|
| Base | 13 / 384 | 0 / 384 | 0.0% | – | 7.95 |
| Agentic SFT | 22 / 384 | 0 / 384 | 0.0% | – | 7.94 |
| **SFT + GiGPO RL** | **128 / 384** | **101 / 384** | **26.3%** | **1.772x** | **6.23** |

补充观察：

- RL 在 101 道成功任务上的 speedup 范围为 1.555x ~ 2.044x，中位数 1.795x，全部超过 1.2x；
- 剩余失败主要集中在编译阶段（256 / 384 未通过编译），其次为编译通过但对拍未通过（27 / 384）；
- 按未见算子家族拆分：`fused_add_rmsnorm` 通过 100/128（78.1%），`matmul_bias_relu` 通过 1/128，`flash_attention` 通过 0/128——RL 收益仍高度集中在单一未见家族，跨家族泛化是后续重点；
- 训练 reward 从 step 1 的 `-0.263` 提升到 step 96 的 `1.506`，平均 response 长度从约 296 token 降到约 50 token；
- GiGPO train step 匹配率 97.9%，pair collision rate 24.5%，分组机制有效但 anchor 仍偏细，存在继续优化空间。

完整表格、速度分布、失败模式分解和数据文件见
[`results/operator-rl-20261224-020530/`](results/operator-rl-20261224-020530/README.md)；
含 9 张图表的完整图解分析见
[`analysis/analysis.md`](results/operator-rl-20261224-020530/analysis/analysis.md)。

## 🗺️ Roadmap

- [ ] CANN Bench Season2 任务转换器（60 算子 / 20 公开 case/算子）
- [ ] Ascend NPU 真实编译、对拍、HAP 测速工具服务
- [ ] 失败步修复轨迹与强模型采样 SFT 数据扩增
- [ ] 多机调度、操作日志、幂等网关与沙盒隔离
- [ ] 多 seed 与多种子实验报告

## 🙏 Acknowledgements

本项目基于以下开源工作与公开资源：

- [verl-agent](https://github.com/langfengQ/verl-agent)：多轮 Agent RL 训练框架；
- [GiGPO](https://arxiv.org/abs/2505.10978)：Group-in-Group Policy Optimization；
- [verl](https://github.com/volcengine/verl)：分布式 RL 训练基础设施；
- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)：基座模型；
- [CANN Bench](https://github.com/hicann/cann-bench) / ops-math：算子任务分类与评测设计参考。

## 📜 License

本项目使用 Apache License 2.0，详见 [LICENSE](LICENSE)。`reference/verl-agent/` 保留其原始许可证与版权声明。

## 📚 Citation

如果这个项目对你的学习或研究有帮助，欢迎引用：

```bibtex
@misc{operator-agentic-rl,
  author = {laowangshini},
  title = {Operator Agentic RL: Ascend C Operator Optimization Agent with GiGPO},
  year = {2026},
  howpublished = {\url{https://github.com/laowangshini/operator-agentic-rl}}
}
```

如果喜欢这个项目，欢迎点一个 ⭐ Star 支持后续更新！
