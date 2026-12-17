# 算子智能体 Agentic RL 项目｜面试准备与批判性自审文档

> **面试前必读：四条不可逾越的工程红线**
>
> 1. **本文档与简历严格区分**：简历文本（[`RESUME_PROJECT.md`](RESUME_PROJECT.md) 及个人 LaTeX 简历）是“30 秒筛选名片”，只用高度克制的三档动词标注真实边界；本文档是“30 分钟深挖底牌”，负责回答**环境怎么定义、轨迹怎么记录、Reward 从哪里来、GRPO/GiGPO 到底在更新什么、与普通 Agent 工程有什么差别**，并主动摊开全部源码级缺陷与改进方案。
> 2. **严禁把模拟器脚本数据当真实训练成果**：本仓库 `results/` 目录中的 `78.6%`、`2.21x`、消融表与图片全部由 `scripts/generate_ideal_results.py` 使用**脚本化策略 + 本地正则特征模拟器**生成，仅用于冻结云端真实运行的目录结构、JSON 字段与指标口径（Contract Baseline）。**真实 GPU 上 Qwen3-4B 的训练收敛与真实 Ascend C 编译 / NPU 上卡测速尚未跑通**，面试时必须主动声明。
> 3. **严禁把“写进代码但未实测/有 Bug 的模块”吹成已验证成果**：不仅要区分 CPU 已验收与 GPU 未实跑，更要主动指出自己代码里实际存在的 Bug（例如 `balance_batch: true` 破坏 `apply_failure_credit_assignment` 步序假设、`OperatorEnv.grade()` 未测速回退丢弃 `best_version`、`SimulatedBackend.features()` 注释关键词可被直接 Hack 等）。
> 4. **态度原则**：宁可坦诚承认“当前只有 CPU 状态机闭环与本地参考接口跑通、真实上卡与大规模纠错数据仍在接入扩增”，也要展现出**对工业级 Agentic RL 完整链路、算法痛点、Infra 边界和现存漏洞的清晰判断力**——让面试官看到你**离工业级只差算力/数据规模，不差认知**。

---

## 0. 简历与面试文档怎么区别开（方法论约束）

参照 Agentic RL 简历与面试文档分离规范：很多候选人把简历写成“缩小版面试文档”，或把“写进设计文档/未跑通的理想方案”写成“已上线成果”。两者在受众、粒度、失败容忍度和语言口径上必须彻底拆开：

| 维度 | 简历（[`RESUME_PROJECT.md`](RESUME_PROJECT.md) / `main.tex`） | 面试文档（本 `INTERVIEW_GUIDE.md`） |
| --- | --- | --- |
| **核心目的** | 30 秒通过筛选：让面试官一眼看清 **业务痛点 + 工业级完整方案 + 诚实进度边界** | 支撑 30 分钟连续追问：**第一性原理取舍 + 源码级实现 + 缺陷自省 + 扩增路线** |
| **受众与信息粒度** | 面向简历筛选与初面提纲：高度抽象、结构化分点（项目背景 / 解决方案 / 进度验证） | 面向资深算法 / Infra / 算子面试官：精确到文件名、行号、公式与 Failure Modes |
| **动词边界** | 严格三档动词分级：<br>① 本地实证：**「完成 / 实现 / 跑通」**<br>② 方案/脚本就绪：**「设计 / 构建流水线」**<br>③ 未接真机/未补齐：**「扩增中 / 接入中」** | 先讲清**代码实际做到哪一行**，再讲**为什么工业界必须那样补齐**，最后主动暴露**当前实现的硬伤与 Bug** |
| **数字口径** | 严格区分「CPU 已实测（3,648 任务 / 11 类不变量 / 3,072 & 192 种子轨迹）」与「理想化模拟基准（78.6% / 2.21x / 0.393 / 68.8% 消融，明确标注模拟口径）」 | 深入拆解 `results/IDEAL_RUN_STATISTICS.md` 指标梯度设计（如 Dev `93.8%`、Test 三家族 `84.4%/78.9%/72.7%` 与碰撞率 `0.3–0.7` 区间），每次均注明“本地模拟契约基线，非真实 GPU/NPU 成绩” |
| **失败与负向结果** | 不堆砌负向踩坑细节，也不用模糊修饰词掩盖未完成状态 | 专设**源码级硬伤审计与 Failed Attempts**，直接剖析 Reward Hacking 漏洞、分布断层与并发同步 Bug |

---

## 1. 源码级诚实审计（Truth Audit）与认真自我批评

### 1.1 逐模块三态进度审计表（对齐实际源码）

| 模块 | 当前真实状态 | 动词定性 | 源码依据与真实边界 |
| --- | --- | --- | --- |
| **五工具强顺序状态机与不变量验收** | CPU 全量跑通 | **实现 / 跑通** | [`environment/operator_env.py`](environment/operator_env.py)、[`environment/verify_environment.py`](environment/verify_environment.py)：实测通过 3,648 任务 × 11 类不变量验收；含写代码作废旧结果、前置顺序硬约束、禁止 `aclnn`/`aclrt` 等静态规则 |
| **算子家族零重叠数据集与 SFT 种子轨迹** | CPU 生成完毕 | **完成 / 跑通** | [`environment/prepare_data.py`](environment/prepare_data.py)（3,072/192/384，12 家族 6/3/3 零重叠）、[`scripts/prepare_sft_data.py`](scripts/prepare_sft_data.py)（3,072/192 多轮 `messages` JSONL） |
| **显式 Harness 与双后端接口抽象** | CPU 跑通 / HTTP 仅本地桩 | **实现 / 完成** | [`harness/operator_harness.py`](harness/operator_harness.py)（结构化 JSON 解析兜底、`step_failed` 标记）、[`environment/tool_backend.py`](environment/tool_backend.py)（`SimulatedBackend` + `HttpToolBackend`）、[`scripts/run_tool_service.py`](scripts/run_tool_service.py)（本地参考 HTTP 服务桩） |
| **五维可见状态 Anchor 与碰撞率统计** | 代码实现，待真卡训练统计 | **实现（代码）/ 待实测** | `OperatorEnv.visible_state_tags()`、`visible_state_key()`、`training/native_adapter.py`（按 `(batch, task_id, anchor)` 统计 `pairwise collision_rate` 与 `step_match_rate`） |
| **失败步后梯度截断与前缀负优势归零** | 代码写入 `verl-agent`，**有步序 Bug 且未实测** | **设计（已写原型，禁写“已解决”）** | `reference/verl-agent/gigpo/core_gigpo.py:386-425`、`rollout_loop.py:379-382`、`ray_trainer.py:358-366`；未在 GPU 运行消融，且与 `balance_batch: true` 冲突（见 1.2 节） |
| **两阶段编排、选模早停与兼容补丁** | 架构与脚本就绪，未在算子 GPU 栈运行 | **设计 / 构建流水线** | [`run.py`](run.py)、[`configs/operator.yaml`](configs/operator.yaml)、[`configs/operator_sft.yaml`](configs/operator_sft.yaml)、`training/operator_monitor.py`、`training/sampling_compat.py`、`training/dataset_compat.py`（`dataset_compat.py:46` 仍标记 `Ray_worker_propagation_or_training_accepted: False`） |
| **工业级 Agent Infra 与防泄漏底座** | 仅停留于设计文档 | **设计** | [`INFRA_GUIDE.md`](INFRA_GUIDE.md)（公开/私有拆库、独立 Verifier、工具网关 `op_id` 幂等、容器沙盒、SQLite/Journal `needs_review` 恢复、原子预算、系统故障隔离） |
| **真实 Ascend C 编译与 NPU 上卡测速** | 仅预留 HTTP 客户端接口 | **接入中** | `HttpToolBackend` 仅约定 `/compile`、`/check_correctness`、`/benchmark`，尚未接通昇腾宿主机 `bisheng` 编译与真实 NPU Profiling |
| **GPU 全量消融、纠错 SFT 与困难算子题库** | 未上卡实跑 / 数据缺失 | **接入中 / 扩增中** | 无本地模型权重；`train` 集缺 `hard` 算子；SFT 缺报错修复轨迹；`rollout.mode: sync` 待改造为异步 |

---

### 1.2 认真自我批评：源码实审发现的八大硬伤（不护短、不遮掩）

如果面试官是资深 RL / Infra / 算子工程师，以下八个问题都是本仓库**白纸黑字存在的代码事实或实测可复现的缺陷**，面试前必须吃透：

1. **【严重 Reward Hacking 漏洞】`SimulatedBackend.features()` 未剥离注释与字符串，注释堆砌关键词即可满分**
   - **代码事实**：[`environment/tool_backend.py`](environment/tool_backend.py) 第 31 行实现了 `strip_comments_and_strings(code)` 且在 `balanced()`（第 42 行）中调用，但第 51 行的 `features(code)` 却直接对原始 `code.lower()` 做子串匹配（`tiling`、`double_buffer`、`vector`、`#pragma unroll`、`PipeBarrier` 等）。
   - **实测复现**：构造仅含 `void k() { // datacopy + tiling + double_buffer + vector + #pragma unroll + PipeBarrier + for + x + y }` 的空函数体，实测直接得到 `compile=True, check_correctness=True, speedup=2.11`！甚至 [`scripts/prepare_sft_data.py`](scripts/prepare_sft_data.py) 第 24 行的 `SEED_CODE` 与 [`scripts/generate_ideal_results.py`](scripts/generate_ideal_results.py) 第 49 行的 `GOOD_CODE`，本身也依靠注释 `// tiling + double buffer + pingpong event_t` 凑够高难度特征分。
   - **结论**：`SimulatedBackend` 只能作纯 CPU 接口契约桩，**绝不能用于训练真实策略**；接真机前必须全量切换为真实编译器 + NPU 硬件执行，静态预筛也必须基于 Clang AST 而非正则子串。

2. **【环境状态机 Bug】`OperatorEnv.grade()` 在“通过编译+对拍但未测速，后续又写新版本”时会丢弃已通过版本（已实测复现）**
   - **代码事实**：[`environment/operator_env.py`](environment/operator_env.py) 中 `_refresh_best()` 仅在 `benchmark()`（第 235 行）和 `finish()`（第 240 行，且仅刷新 `max(self.versions)`）被调用，在 `check_correctness()` 通过时（第 215 行）**未调用** `_refresh_best()`；同时 `grade()` 第 269-271 行的兜底逻辑是 `max(compiled)`（只看编译通过）。
   - **实测复现**：输入 `v1` 通过 `compile` + `check_correctness`（未调用 `benchmark`）→ `write_code` 写入仅通过 `compile` 但未通过 `check_correctness` 的 `v2` → `finish()` → `grade()` 实测返回 `selected_version=2, success=False, reward=-0.62`，把已经通过全部对拍测试的 `v1` 直接丢弃！
   - **改进方向**：应在 `check_correctness()` 通过时立即调用 `self._refresh_best(version=v['version'])`，并在 `grade()` 兜底逻辑中优先回退到 `compiled and correctness_passed` 的最新版本。

3. **【RL 训练时序 Bug】`configs/operator.yaml` 开启 `balance_batch: true` 会击穿 `apply_failure_credit_assignment` 的步序假设**
   - **代码事实**：[`configs/operator.yaml`](configs/operator.yaml) 第 256 行默认开启 `trainer.balance_batch: true`。在 `ray_trainer.py` 第 1133-1134 行，`self._balance_batch(batch)` 明确注释 `Note that this breaks the order of data inside the batch`，它会按 token 长度对 batch 行做跨 DP rank 重排（`batch.reorder(global_idx)`）。
   - **冲突根因**：`core_gigpo.py` 第 410-411 行的 `apply_failure_credit_assignment` 却假设 `# Rows are appended in trajectory step order by the rollout collector. rows.sort()`——一旦开启 `balance_batch`，`rows.sort()` 排序的是**重排后的 batch 下标**而非真实轨迹步序，且 `DataProto` 中并未携带显式 `step_index` 字段！结果可能把失败前的有效步骤当成“失败后”截断，或把失败后步骤当成“前缀”保留。
   - **改进方向**：在 `rollout_loop.py` 中显式写入 `step_idx`（从 0 递增的步序号）并按 `step_idx` 排序后再执行失败截断，同时必须在 GPU 上补齐单元测试与消融对照。

4. **【Harness 防御与上下文缺口】`max_history_chars` 形同虚设、`HttpToolBackend` 绕过前置 lint、JSON 解析无代码块容错**
   - **代码事实**：[`harness/operator_harness.py`](harness/operator_harness.py) 第 49 行接收 `max_history_chars=12000` 并存入 `self.max_history_chars`，但在 `model_text()` / `format_history()` 中**从未使用**，而 [`configs/operator.yaml`](configs/operator.yaml) 第 18 行配置 `truncation: error`——真实多轮写几版几百行 Ascend C 代码 + 编译报错日志后极易超过 `max_prompt_length=6144` 并直接抛异常崩掉训练；
   - `parse_action()` 仅执行裸 `json.loads(text)`，输入带 ````json ... ```` 代码块包裹时直接返回 `{}, False` 并触发 `step_failed=True`（已实测复现）；
   - `OperatorEnv.compile()` 第 193 行直接调用 `self.backend.compile()`，未在 Env 侧统一前置执行 `lint(code)`，切换为 `HttpToolBackend` 后若远端服务漏检，`aclnn`/`aclrt` 等静态拦截即失效。

5. **【数据分布断层】训练集零 `hard` 题、测试集全 `hard` 题，存在结构性外推失真**
   - **代码事实**：[`data/operator-v3/manifest.json`](data/operator-v3/manifest.json) 显示 `train`（3,072 题）仅含 `easy`（1,536）与 `medium`（1,536），**`hard` 为 0 题**（`verify_environment.py:91` 甚至注释 `# train split has no hard task`）；而 `test`（384 题）**全部为 `hard`**（`fused_add_rmsnorm`、`matmul_bias_relu`、`flash_attention`）。
   - **后果**：从 elementwise / 简单 reduction 到 FlashAttention 存在多级 UB Tiling、Cube/Vector 流水协同、Online Softmax 数值稳定等质变难点，训练集完全缺失 `hard` 算子会导致零样本外推严重失真。
   - **改进方向**：在坚持家族零重叠的前提下，必须在训练集补充中等偏难及困难算子家族（如 `LayerNormBackward`、`RoPE`、`SwiGLU`、`Matmul` 分块变体），做难度课程采样。

6. **【SFT 冷启动单一】`prepare_sft_data.py` 只有单模板无错样本，未教模型“怎么修编译/精度报错”**
   - **代码事实**：[`scripts/prepare_sft_data.py`](scripts/prepare_sft_data.py) 对全部 3,072 题注入**同一段** `SEED_CODE`（计算体都是 `x + x*x`，与具体算子公式无关）和固定 5 步无错模板。
   - **后果**：该 SFT 只教会了工具 JSON 格式与调用顺序，**完全没有示范“编译报 UB 溢出/语法错怎么改”“精度误差大怎么改 FP32 累加”**，进入真实编译环境后 RL 探索效率会很差。

7. **【算法边界未验证】一刀切失败步截断可能误伤“自修复动作”，且兼容补丁未在算子 GPU 环境验收**
   - **理论副作用**：`apply_failure_credit_assignment` 对 `mean_reward < 0` 的轨迹截断首个 `step_failed` 之后的所有步。若模型第 2 步编译失败、第 3 步其实**成功修复了编译**但第 4 步对拍未过（总分仍 `< 0`），一刀切会抹掉第 3 步“修编译成功”的有效恢复信号。
   - **兼容补丁状态**：`training/sampling_compat.py` 与 `training/dataset_compat.py` 继承自退货参考骨架，面向 Linux GPU 依赖栈（vLLM 0.11.0 / datasets 2.14.4），尚未在算子仓库真实 GPU 集群跑通验收（`dataset_compat.py:46` 仍标注 `Ray_worker_propagation_or_training_accepted: False`）。

8. **【吞吐阻塞与 Infra 脱节】同步 Rollout 阻塞 GPU、`HttpToolBackend` 遇超时直接崩溃、生产底座未合入主干**
   - **代码事实**：`configs/operator.yaml:105` 为 `rollout.mode: sync`，真实 `bisheng` 编译 + NPU 测速动辄十余秒至数十秒，同步等待会严重拖垮 GPU 利用率；`HttpToolBackend._post()`（`tool_backend.py:181-182`）遇到 `URLError`/`TimeoutError` 直接 `raise RuntimeError`（已实测复现），会直接打断整批 rollout，而非返回结构化 `system_error` 供训练器剔除重采样；`OperatorEnv` 仍同时持有 `spec` 与 `oracle`，[`INFRA_GUIDE.md`](INFRA_GUIDE.md) 的物理拆库、独立 Verifier、网关幂等与沙盒隔离尚未合入主干代码。

---

## 2. 工业方案总览：必须讲清楚的五件事

任何经得住深挖的 Agentic RL 项目，都必须系统答清五件事——下表给出“工业级完整设计”与“本仓库当前落地”的清晰边界：

| 核心模块 | 工业级完整方案（设计目标） | 当前仓库实现与真实进度 |
| --- | --- | --- |
| **1. 任务环境** | 公开 `spec` 与私有 `oracle` 物理拆库；统一工具网关（schema 校验、限流熔断、`op_id` 幂等）；不可信代码容器沙盒隔离（非 root、只读根文件、禁外网）；昇腾宿主机执行真实 `bisheng` 编译与防缓存 NPU 测速 | `OperatorEnv`（5 工具强顺序状态机、防 `aclnn`/`aclrt` 拦截、历史最优结算）+ `SimulatedBackend` / `HttpToolBackend` 接口抽象；已完成 3,648 任务 × 11 不变量 CPU 验收；真机服务与沙盒网关**接入中** |
| **2. 动作空间** | 结构化 Tool-Call（写代码、静态预筛、编译、功能对拍、Profiling 测速、结束）；前置 Clang AST 语法/合规预筛避免无效上卡；容错 JSON 与历史上下文摘要压缩 | `TOOLS = {write_code, compile, check_correctness, benchmark, finish}`；`OperatorHarness` 统一解析与写回；AST 预筛与多轮上下文裁剪**扩增中** |
| **3. 训练轨迹** | 异步多轮 Rollout 池；记录 prompt/response、`loss_mask`、`anchor`、失败步分类（区分模型错误 vs 系统故障）；SQLite/Journal 断点恢复与 `needs_review` | `OperatorBatch.record` 输出 `reset`/`step`/`collision_stats` JSONL；`native_adapter.py` 对接 `verl-agent` 记录 `uid`/`traj_uid`/`anchor_obs`/`step_failed`；异步队列与故障隔离**接入中** |
| **4. 奖励与优化** | 纠错 SFT 冷启动 → 过程里程碑 + 连续分层奖励 + 动态采样（`filter_groups`）；步骤级 Anchor 归因 + 恢复感知的失败信用分配；独立 Verifier 离线复算 | 分层连续奖励（编译失败 `-1.0` < 对拍失败 `-0.5+误差分` < 通过 `1.0+log(speedup)` - `0.02×步数`）；五维 Anchor GiGPO + `pairwise` 碰撞率监控；纠错 SFT 与 GPU 消融**接入/扩增中** |
| **5. 评测闭环** | 家族+能力阶梯分层切分（含训练期困难算子）；L0 契约验收 → L1 Dev 选模 → L2 冻结 Test 硬件实测 → L3 共同成功子集效率与 Badcase 归因 → 线上回流飞轮 | 已实现按家族零重叠切分（3,072/192/384）与 Dev 三层选模早停框架；真实硬件评测、困难训练集与多轮报错 Badcase 回流**扩增中** |

### 2.1 端到端异构解耦架构（路径 A → 路径 B）

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 训练侧（NVIDIA GPU：成熟 verl-agent + vLLM + FSDP 生态，零框架移植风险） │
│  1) 阶段一 Agentic SFT（多轮 messages）→ 阶段二 GiGPO RL（4任务 × 8轨迹） │
│  2) OperatorHarness 拼装历史、解析动作、判定 step_failed、采集 Anchor      │
│  3) 仅把公开 spec/task_id/code 发往工具网关，隐藏用例与参考实现不出宿主机    │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Black-box HTTP (HttpToolBackend)
                                ▼  /compile, /check_correctness, /benchmark
┌─────────────────────────────────────────────────────────────────────────┐
│ 工具执行侧（昇腾宿主机 / 现阶段本地 SimulatedBackend & run_tool_service 桩）│
│  1) 前置 AST/静态规则拦截同名 aclnn、aclrt、读参考源码与缓存作弊             │
│  2) 独立隔离工作区执行 bisheng 编译 → 随机形状/边界数据对拍 → 随机地址 NPU 测速 │
│  3) 统一返回结构化 {ok, passed, errors/error_level/speedup, sys_error}    │
└─────────────────────────────────────────────────────────────────────────┘
```

- **为什么先选路径 A（GPU 训练 + 昇腾黑盒工具服务）而不是直接全昇腾（路径 B）？**
  多轮 Agentic RL 对训练引擎（FSDP + vLLM 权重同步 + 动态长度 + 多轮 mask）极敏感。先把训练留在成熟的 `verl-agent` GPU 栈，把 `bisheng` 编译与 NPU 测速封装成黑盒 HTTP 服务，既保护隐藏测试用例不进入训练端，又能先把算法链路跑稳，后续再平滑迁移至全昇腾训练栈（路径 B）。

### 2.2 简历逐句映射到面试展开

1. **状态机与显式 Harness**（`实现 / 完成`）：
   - 讲清 `OperatorHarness` 与 `rollout_loop` 解耦的价值（训练/本地验证/HTTP 服务复用同一套上下文与 `step_failed` 逻辑）；
   - 讲清强顺序状态机 + `write_code` 作废旧结果 + `best_version` 结算的设计动机（防止“激进优化改崩版本导致全盘归零”），并**主动补上**已发现的“未测速即被新版本覆盖”的代码 Bug 与修复方案。
2. **粗粒度归因与信用分配**（`实现` + `设计`）：
   - 讲清连续高维算子代码下原版 GiGPO 精确文本匹配退化（`step_group=1` → 退化为 GRPO）的痛点，引出五维可见状态 Anchor 与 `pairwise collision_rate`（目标 `0.3–0.7`）；
   - 讲清失败步截断与单侧归零的动机，同时**诚实定性为“已写原型代码但待消融”**，并主动指出 `balance_batch: true` 破序 Bug 与“误伤自修复动作”的边界。
3. **两阶段训练与评测流水线**（`设计 / 构建流水线`）：
   - 讲清为何 4B 模型必须先 SFT 再 RL（Tool JSON 与 Ascend C API 冷启动先验），以及 `prepare_sft_data.py` 单模板无纠错数据的不足；
   - 讲清分层连续奖励的优先级单调性与 `log(speedup)` 防方差爆炸设计、Dev 三层选模逻辑，以及 vLLM `sampling_type` 缓存污染的根因与修复设计。
4. **工业级 Infra 与防泄漏**（`设计` + `接入/扩增中`）：
   - 讲清按家族零重叠切分及当前 `train` 缺 `hard` 题的教训；
   - 展开 [`INFRA_GUIDE.md`](INFRA_GUIDE.md) 六块 P0 改造：公开/私有拆库、独立 Verifier、工具网关 `op_id` 幂等、容器沙盒、操作日志 `needs_review` 恢复、**系统故障与模型错误奖励语义隔离**。

---

## 3. 环境怎么定义与动作空间

### 3.1 五工具协议与强顺序状态机（[`environment/operator_env.py`](environment/operator_env.py)）

| 工具 | 参数 | 作用 | 状态机硬约束与防作弊边界 |
| --- | --- | --- | --- |
| `write_code` | `code`（非空且 $\le 16000$ 字符） | 提交新版本 Ascend C 代码，版本号 `+1` | 立即作废旧版本的编译/对拍/测速状态；同一代码哈希走环境内确定性缓存（幂等） |
| `compile` | 无 | 编译当前版本，返回 `passed` 与截断后错误日志（1,200 字符上限） | 必须先 `write_code`；本地模拟器中 `lint()` 拦截 `\baclnn\b`、`\baclrt\b`、`read_reference`、`cache_output`、`system/popen/fopen` 及参考头文件 |
| `check_correctness` | 无 | 与宿主机隐藏参考实现对拍 | 必须先 `compile` 通过；只返回 `passed` 与 `max_error_level`（`pass`/`small`/`medium`/`large`），**绝不返回隐藏用例输入** |
| `benchmark` | 无 | 测算相对参考实现的加速比 | 必须先 `check_correctness` 通过；真机端要求随机更换输入地址与数据防 L2 Cache 作弊 |
| `finish` | 无 | 主动结束轨迹并按最优版本结算 | 也支持达到 `max_steps=8` 自动以 `step_limit` 结算 |

### 3.2 环境不变量与工业级工具治理补齐

[`environment/verify_environment.py`](environment/verify_environment.py) 在全部 3,648 个任务上验收了 **11 类环境不变量**（隐藏用例不进观察、Anchor 独立于 `oracle`、家族零重叠、工具强顺序、写代码作废旧结果、同代码幂等、禁止 `aclnn`/读源码、非法动作不崩溃、步数耗尽结算、奖励严格单调分档、`reset` 状态隔离）。

但在工业级落地时，内存环境还必须通过 [`INFRA_GUIDE.md`](INFRA_GUIDE.md) 补齐 **6 项 P0 级基础设施**：

1. **物理拆库与独立 Verifier**：当前 `OperatorEnv` 仍同时持有 `spec` 与 `oracle`；工业部署必须拆为只读 `public_case` 与宿主机私有 `oracle`，终局评分由独立 `verifier.py` 基于原始案例与操作日志重算，不信任沙盒内文件或模型自判。
2. **统一工具网关与 `op_id` 幂等**：所有工具调用经过统一网关做 schema 校验、限流、熔断与审计；写操作/远程编译先记意图日志并分配 `op_id`，再执行、再落盘结果，防止超时重试造成重复副作用。
3. **不可信代码执行沙盒**：编译与运行模型生成代码必须在独立容器/工作区（非 root、只读根文件、禁外网、CPU/内存/进程数与超时限制），防 `../` 路径穿越与符号链接越界；而纯内存模拟阶段无需每 episode 起容器，保证高吞吐。
4. **操作日志与 `needs_review` 中断恢复**：工具请求发出但因崩溃/超时未拿到结果时，状态进入 `needs_review` 并保留已落盘结果，绝不静默重发有副作用的调用。
5. **预算持久化与原子预占**：除 `max_steps=8` 外，持久化 `max_model_calls`、`max_tool_calls`、`max_tokens` 与 `deadline`，并发下调用前原子预占额度，失败/未知用量不退还。
6. **奖励语义区分“模型错误”与“系统故障”**：
   - 模型参数/语法/跳步错 → 记 `invalid_attempts` 并按配置惩罚；
   - 工具正常返回的编译失败/对拍失败 → 属于正常负向反馈，进入连续奖励；
   - 网关 `5xx`/超时/连接断开 → 标记 `system_error`（当前 `HttpToolBackend` 仍会直接抛 `RuntimeError`），训练时踢出或重采样，**绝不扣模型分数**。

### 3.3 算子场景常见 Badcase 与修复路径

| Badcase | 现象 | 根因 | 修复方案 |
| --- | --- | --- | --- |
| **跳步刷分** | 未编译直接 `check_correctness` 或未对拍直接 `benchmark` | 模型贪图加速比或忽视状态约束 | 环境硬返回 `ok=False` + 计入 `invalid_attempts` + 配置 `invalid_action_penalty_coef=0.1` |
| **改崩历史可用版本** | 第 2 步已对拍通过，第 4 步加 `double_buffer` 改崩编译 | 激进优化缺乏兜底回退 | 维护 `best_version` 结算（且需修复当前未测速版本的结算遗漏 Bug） |
| **注释关键词欺骗** | 仅在注释堆砌优化关键词骗过本地模拟器 | `tool_backend.features()` 未调用 `strip_comments_and_strings()` | 严禁用本地模拟器训练，切换真机 `bisheng` + NPU 执行，前置 Clang AST 检查 |
| **多轮上下文溢出** | 反复写长代码 + 报错日志撑爆 6144 token | `OperatorHarness.max_history_chars` 未实装裁剪 | 保留初始 `spec` + 最近 `K` 轮完整交互 + 历史代码仅保留版本号与截断 diff/错误摘要 |
| **调用官方库作弊** | 直接调用 `aclnnSoftmax` 或读参考源码 | 投机走捷径 | `OperatorEnv.compile()` 前置统一 `lint()` + 远端容器物理无参考源码挂载 |

---

## 4. 数据构建与轨迹怎么记录

### 4.1 算子任务划分与局限性（[`environment/prepare_data.py`](environment/prepare_data.py)）

数据以固定种子 `20261216` 构造 12 个公开算子家族（共 **3,648** 题），**按算子家族全局零重叠切分**：

- `train`（3,072 题，6 家族 × 512）：`add`、`mul`、`relu`（easy 1,536）；`reduce_sum`、`reduce_max`、`softmax`（medium 1,536）；**`hard=0`（明确缺陷）**。
- `dev`（192 题，3 家族 × 64）：`sigmoid`（easy）、`gelu`（medium）、`layernorm`（hard）。
- `test`（384 题，3 家族 × 128）：`fused_add_rmsnorm`、`matmul_bias_relu`、`flash_attention`（**全部为 `hard`**，held-out 融合与 Attention 算子）。

样本导出到训练 Parquet（`native_adapter.export_rows`）时，**只允许传入 `{task_id, split, fingerprint}`** 作为 `env_kwargs`，隐藏用例 `hidden_cases` 与 `baseline_factor` 留在 `oracle` 中不进入模型输入，并在 `OperatorBatch.reset()` 强校验同组 8 条轨迹任务一致且 SHA-256 指纹匹配。

### 4.2 轨迹双侧怎么记录（主机审计 JSONL + 训练器 `DataProto`）

1. **主机侧审计日志**（[`training/native_adapter.py`](training/native_adapter.py) `OperatorBatch.record` 写入 `OPERATOR_TRACE_DIR/{split}-{pid}.jsonl`）：
   - `reset` 事件：时间、split、batch 序号、slot、`task_id`、公开初始 `observation`；
   - `step` 事件：slot、`task_id`、`step`、决策前五维 `anchor` 及明文 `anchor_tags`、模型原始 `response`、环境 `result`（含 `observation`/`ended`）、`step_failed` 布尔标记；若结束则附 `grade`（未结束时 `grade=null`）；
   - `collision_stats` 事件：每批结束后统计 `total_steps`、`matched_steps`、`step_match_rate`、`pair_hits`、`total_pairs`、`collision_rate`、`groups_ge2`、`max_group`。
2. **训练器侧张量与元数据**（`rollout_loop.py` + `ray_trainer.py`）：
   - `uid`（同任务 8 条轨迹共享的组 ID）与 `traj_uid`（单条轨迹 ID）；
   - `active_masks`（已结束 slot 不再累积有效步）、`response_mask`（仅对模型生成 token 算梯度，工具返回的编译/对拍日志不计入 loss）；
   - `anchor_obs`（由 `OperatorEnv.visible_state_key()` 生成的五维标签 SHA-256）；
   - `step_failed`（由 `OperatorHarness.step` 写入 `info['step_failed']`，再由 `rollout_loop.py:380` 写入 `batch.non_tensor_batch['step_failed']`）；
   - `rewards`（仅终局步写入 `env.grade()['reward']`，其余步为 `0.0`，再按 `gamma=0.9` 反算折扣回报 `step_rewards`）。

---

## 5. Reward 从哪里来与 GRPO / GiGPO 到底在更新什么

### 5.1 分层连续奖励公式与数学直觉

[`environment/operator_env.py`](environment/operator_env.py) 的 `grade()` 按最优版本结算连续标量奖励：

```text
基础奖励 base_reward：
  未编译 / 编译失败：              -1.0
  编译通过、对拍失败：             -0.5 + error_quality     (small=0.30 / medium=0.15 / large=0.0)
  编译且对拍通过（已测速）：        1.0 + log(max(speedup, 0.1))
  编译且对拍通过（未测速）：        1.0 + log(0.5) ≈ 0.306853  （保守结算，倒逼完成测速）

最终轨迹奖励：
  reward = base_reward - 0.02 × steps
  并叠加 token 级无效动作惩罚：invalid_action_penalty_coef = 0.1（configs/operator.yaml 已开启）
```

**为什么这样设计权重边界？**
- **严格单调分档**：`编译不过 (-1.0) < 对拍不过 (-0.5 ~ -0.2) < 通过未测速 (~0.31) < 1.0x 测速 (1.0) < 2.0x 加速 (1.69)`，保证“先写对”永远高于“未写对”；
- **加速比取 `log`**：防止某道简单 elementwise 算子刷出 `10x` 加速比把同批优势方差撑爆；
- **低权步数惩罚（`0.02/步`）**：8 步最多只扣 `0.16`，鼓励精简步骤但不会逼模型第 1 步直接 `finish` 逃避惩罚。

### 5.2 GRPO 在更新什么？

对同一任务采样 $G=8$ 条轨迹，每条轨迹得到终局标量回报 $R_i$。普通 GRPO 计算组内相对优势（无 Critic 网络，以组内均值作为基线）：

$$
A_i^{\text{episode}} = \frac{R_i - \operatorname{mean}(R_{1:G})}{\operatorname{std}(R_{1:G}) + \epsilon}
$$

本配方设置 `algorithm.gigpo.mode = mean_norm`（`remove_std = True`），**只减均值不除标准差**，避免小批量或接近收敛时组内方差过小把微小差异放大成梯度爆炸。该优势广播到轨迹内所有有效 `response_mask` token 上，配合 PPO Clip 目标更新策略（`clip_ratio = 0.2`，关闭 KL loss）：

$$
\mathcal{L}(\theta) = -\mathbb{E}\left[\min\left(r_t(\theta)\hat{A}_t,\ \operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]
$$

**普通 GRPO 的缺陷**：同一条轨迹的所有步骤共享同一个标量 $A_i^{\text{episode}}$。若某轨迹前 2 步写出了正确内核并编译通过，第 3 步改坏导致整条轨迹失败，GRPO 会连同前 2 步一起给负梯度；且它无法比较“同处于编译通过但误差偏大这一局面时，到底哪种修改动作后续回报更高”。

### 5.3 GiGPO 为什么需要五维可见状态 Anchor 与 Pairwise 碰撞率？

GiGPO 在 $A^{\text{episode}}$ 基础上叠加步骤级相对优势 $A^{\text{step}}$（`step_advantage_w = 1.0`，折扣因子 `gamma = 0.9`）：

$$
A = A^{\text{episode}} + w \cdot A^{\text{step}}
$$

1. **为什么不能用原版 GiGPO 的文本精确匹配？** 退货客服场景状态有限，8 条轨迹很容易出现一模一样的观察文本；但算子优化每轮产生的 C++ 代码和报错日志是高维连续文本，几乎不可能字面相等。直接哈希观察文本会导致每个 step group 大小永远为 1，$A^{\text{step}} \equiv 0$，**GiGPO 直接退化为普通 GRPO**。
2. **五维可见状态 Anchor 设计**（`OperatorEnv.visible_state_tags()`）：
   ```text
   anchor = (
     difficulty,   # easy / medium / hard
     compile,      # not_compiled / compile_failed / compile_passed
     correctness,  # not_checked / error_large / error_small / passed
     performance,  # not_benchmarked / slower / near_baseline / faster
     round         # 1-3 / 4-6 / 7+
   )
   ```
   只取策略当前可见的离散进展状态并做 SHA-256 哈希，**严禁包含 `oracle` 或代码全文**。
3. **Pairwise 碰撞率监控**（[`training/native_adapter.py`](training/native_adapter.py)）：
   $$
   \text{collision\_rate} = \frac{\sum_{t, a} \binom{c_{t,a}}{2}}{\sum_{t} \binom{N_t}{2}}
   $$
   其中 $c_{t,a}$ 为任务 $t$ 的 8 条轨迹中命中同一 `anchor` $a$ 的步数，$N_t$ 为该任务本批总步数。它比简单的 `step_match_rate`（`matched_steps / total_steps`）更严格，目标控制在 **`0.3–0.7`** 健康区间（低于 `0.3` 说明标签太细或组内轨迹太少，需放宽桶粒度，例如本仓库将轮次桶设成粗粒度的 `1-3 / 4-6 / 7+`；若接近 `1.0` 则说明状态过粗失去了局面区分度）。

### 5.4 失败步信用分配修正（动机、现状与待修 Bug）

- **动机**：多轮写代码时，某一步出现非法动作、编译失败或对拍失败后，后续轮次的乱改往往由错误状态诱发；把整条负轨迹的负优势均匀压到失败前已成立的步骤会造成“连坐污染”。
- **原型代码实现**（`core_gigpo.py:386-425`）：当轨迹 `mean_reward < 0` 且存在 `step_failed` 时，定位首个失败步 `first_fail`：
  1. `rows[first_fail + 1:]` 的 `advantage` 和 `response_mask` 全部置 `0`（截断失败后被污染轨迹的梯度）；
  2. `rows[:first_fail]` 执行 `torch.clamp(adv, min=0.0)`（前缀负优势单侧归零，保住失败前有效分析）。
- **必须向面试官摊开的工程现状与 Bug**：
  - 目前**尚未在真实 GPU 上做过对照消融**；
  - `configs/operator.yaml:256` 开启 `balance_batch: true` 后，`ray_trainer.py` 会打乱 batch 行顺序，导致 `core_gigpo.py:411` 的 `rows.sort()` **失效**，实盘运行前必须显式传入 `step_idx` 按真实步序排序；
  - 当前按首个 `step_failed` 一刀切截断后续步骤，未识别“失败后又成功修复编译”的局部正跃迁（`compile_failed → compile_passed`），有误伤恢复动作的理论风险。

---

## 6. 训练闭环、工程兼容坑与理想化基线口径

### 6.1 一次训练更新发生什么与关键配方

1. 每批抽取 `4` 个训练算子任务，每任务复制 `8` 条轨迹 slot（共 `32` 条），`OperatorBatch.reset` 校验任务 ID 与数据集指纹；
2. 最多 `8` 轮交互：vLLM（`temperature=1.0`, `max_response_length=1024`, `max_prompt_length=6144`）生成 JSON 动作 → `OperatorHarness.step` 解析并调用环境执行 → 回写观察、记录 `anchor` 与 `step_failed`；
3. 计算终局 `grade()['reward']` 与 `gamma=0.9` 折扣 `step_rewards`；
4. 汇总本批 `pairwise collision_rate`；计算 GiGPO 联合优势与失败步掩码修正；
5. PPO（FSDP、`lr=1e-6`、`clip=0.2`、`ppo_epochs=1`、`grad_clip=1.0`、无 KL loss）更新 Actor；
6. 每 `8` 步在 192 题 Dev 集做确定性评测（`temperature=0, n=1`），`training/operator_monitor.py` 按 `(correctness_passed, avg_speedup, -actions)` 字典序选模；至少 `24` 步后连续 `3` 次 `correctness_passed` 无提升触发早停；
7. 最多 `96` 步，仅保留当前步与历史最佳步检查点，其余清理并写入 `retired-checkpoints.jsonl`；最后用独立 Test（384 题）一次性冻结评测。

### 6.2 工程兼容设计（源自固定栈踩坑，待算子 GPU 实测验收）

1. **vLLM 0.11 `sampling_type` 缓存污染**（[`training/sampling_compat.py`](training/sampling_compat.py)）：
   - **根因**：Dev 评测时将 `SamplingParams.temperature` 临时改为 `0.0`，vLLM 0.11 会在对象 `__dict__` 缓存 `sampling_type = GREEDY`。切回训练 `temperature=1.0` 若未清理该缓存，8 条采样轨迹会退化为完全相同的确定性输出，使 GRPO/GiGPO 组内相对优势全部归零。
   - **设计方案**：在 `update_sampling_params` 上下文进入与退出（`finally`）时均执行 `params.__dict__.pop('sampling_type', None)`。
2. **`datasets / fsspec` 本地文件系统误判**（[`training/dataset_compat.py`](training/dataset_compat.py)）：
   - **根因**：固定版本栈（`datasets==2.14.4` + `fsspec==2026.9.0`）把 `LocalFileSystem().protocol` 元组误判为远程文件系统。
   - **设计方案**：进程内 monkey patch `is_remote_filesystem`，不改动 site-packages 源文件，并校验源码 SHA-256 不变；在算子环境尚待 Ray worker 实卡联调验收。
3. **Ray 分布式 Worker 注入**（[`configs/operator.yaml`](configs/operator.yaml)）：通过 `ray_init.runtime_env.worker_process_setup_hook = native_adapter.install` 在子进程启动时自动注册环境、监控与补丁。

### 6.3 `results/` 理想化模拟输出（契约基线，非实测成绩）

`results/` 中的 `78.6% (302/384)`（`fused_add_rmsnorm` 84.4% / `matmul_bias_relu` 78.9% / `flash_attention` 72.7%）、`2.21x` 加速比、Dev `180/192 (93.8%)`、`0.393` 碰撞率以及 GRPO / 去失败步截断消融报告全部由 `scripts/generate_ideal_results.py` 生成。**合法用途**是：
- 冻结云端 GPU/NPU 跑通后的输出目录、`collision-summary.json`、`development-selection.json` 字段与五组对照实验矩阵，便于自动比对验收；
- 在简历与白板讨论中以**明确标注“理想化模拟基准”**的方式展示可量化目标、家族难度梯度与碰撞率健康区间（`0.3–0.7`）。**任何情况下都不得将模拟指标冒充为真实 NPU 硬件成绩。**

---

## 7. 评测闭环、高频压力追问与诚实话术

### 7.1 五层评测闭环（L0–L4）

| 层级 | 评什么 | 当前实现状态 | 工业补齐方向 |
| --- | --- | --- | --- |
| **L0 环境验收** | 状态机、防泄漏、幂等、奖励单调性 | **已跑通**：3,648 任务 × 11 不变量 CPU 验收 | 增加契约测试、网关故障注入、沙盒越界测试 |
| **L1 Dev 选模** | 泛化趋势与早停 | **已构建流水线**：192 题每 8 步 `temperature=0` | 增加按难度/算子结构切片与单步耗时监控 |
| **L2 冻结 Test** | 未见算子家族 OOD 表现 | **已划定数据**：384 题 `hard` 融合/Attention | 接真机 NPU 实测，引入 CANN Bench 边界 tail case |
| **L3 行为与消融** | 共同成功子集效率、碰撞率、Badcase | **框架就绪 / 仅模拟输出** | 真实 GPU 跑通 Base / SFT / GRPO / GiGPO / 去截断消融 |
| **L4 生产回流** | 错误聚类与新题沉淀 | **设计阶段** | 收集真实编译报错与高精度失败 Badcase 反哺 SFT 与困难题库 |

### 7.2 高频压力面试 Q&A（含源码级防穿帮答法）

- **Q1：我看你简历把“真实 Ascend C 编译/GPU 实测”写在了接入中，那你这个项目到底跑通了什么？没跑过真卡怎么证明你的 RL 设计有效？**
  > 非常坦诚地划清边界：**已经跑通并实证的**是五工具强顺序状态机、3,648 个按家族零重叠任务的 11 类不变量 CPU 验收、3,072/192 多轮 SFT 种子轨迹构建、显式 Harness 与本地 HTTP 服务桩联调；**尚未跑通的**是真实 `bisheng` 编译与 NPU 测速接入、以及云端 GPU 上 Qwen3-4B 的实际 RL 收敛消融。之所以没包装数字，是因为我知道本地 `SimulatedBackend` 连注释关键词都能 hack（我自己审计代码就定位到了 `features()` 没调用 `strip_comments_and_strings()` 的漏洞），拿它当真成绩毫无意义。但我已经把环境契约、防泄漏划分、五维 Anchor 碰撞率监控、异构解耦网关和完整消融口径全部搭建对齐，现在差的是算力与真机接入后的实测迭代，而不是方法论认知。

- **Q2：你审计代码还发现了哪些自己实现的真实 Bug？**
  > 我主要定位出四个硬伤：第一，`configs/operator.yaml` 默认开启 `balance_batch: true` 会按长度重排 batch，直接打破 `core_gigpo.py` 里 `apply_failure_credit_assignment` 依赖 `rows.sort()` 还原轨迹步序的假设；第二，`OperatorEnv` 只在 `benchmark()` 时刷新 `best_version`，若 v1 过了对拍没测速、v2 只过了编译没过对拍就 `finish()`，`grade()` 会错误回退选中 v2 判失败；第三，`OperatorHarness` 定义了 `max_history_chars=12000` 却没做截断，多轮长代码会触发 `truncation: error` 崩溃；第四，`HttpToolBackend` 遇超时直接抛 `RuntimeError`，尚未做到系统错误与模型错误的奖励隔离。这些都是接真机上卡前 P0 要修的工程项。

- **Q3：`train` 集零 `hard` 题、`test` 集全 `hard` 题（FlashAttention 等），真实训练能泛化过去吗？**
  > 大概率无法直接零样本泛化，这是当前数据构造的一个明确缺陷。从加减乘除/Softmax 直接写对 FlashAttention 的多级 UB Tiling、Cube/Vector 协同与 Online Softmax 数值稳定并不现实。家族零重叠是为了防止背模板，但正确的工业切分必须在保证家族不重合的同时，在训练集补充涵盖多维分块、流水同步与融合特征的困难算子（如 `LayerNormBackward`、`SwiGLU`、`RoPE`、`Matmul` 分块变体），按难度做课程学习，再把 `flash_attention` 等未见组合留作 Test OOD 评测。

- **Q4：SFT 种子轨迹全是一次成功的 5 步无错模板，这会带来什么问题？**
  > 这种 SFT 只能教会 Tool JSON 格式和调用顺序，教不会模型“怎么看懂编译报错、怎么修 UB 溢出或 FP32 累加精度问题”。真实编译环境下模型首轮写错是大概率事件，没有错误恢复先验会导致 RL 早期大量无效探索。下一步扩增 SFT 时，必须用强模型在真实编译/对拍环境中采样**“报错 → 定位 → 改写 → 通过”的多轮纠错轨迹**。

- **Q5：失败步梯度截断（`failure_truncation`）+ 前缀负优势单侧归零，有没有副作用？**
  > 有两个明确边界：第一，如果第 2 步编译失败、第 3 步其实成功修复了编译只是第 4 步对拍未过（整条轨迹总分仍 `< 0`），一刀切截断首个失败步之后所有步会把第 3 步的有效修复信号抹掉，后续应结合 Anchor 跃迁（如 `compile_failed → compile_passed`）识别有效恢复步；第二，必须先把 `step_idx` 显式传入 `DataProto`，修掉 `balance_batch` 导致 `rows.sort()` 步序错乱的 Bug，再做“截断 vs 不截断”的真实 GPU 消融。

- **Q6：如果真正接入昇腾主机做大规模训练，你最先改哪三件事？**
  > 1) **同步改异步 + 前置 Clang 预筛**：把 `rollout.mode: sync` 改为异步队列，避免 GPU 等待数十秒的编译测速；语法不合法或触发禁调规则的代码直接在 CPU 端拦截不上卡；
  > 2) **修 Bug 并补齐 P0 Agent Infra**：修掉 `OperatorEnv.grade()` 与 `balance_batch` 步序 Bug；将 `oracle` 物理剥离出训练进程并建独立 Verifier；`HttpToolBackend` 网关补全容器沙盒、`op_id` 幂等与系统故障码隔离；
  > 3) **扩增数据与动态采样**：训练集补齐困难算子与纠错 SFT 轨迹，开启 `filter_groups` 动态采样过滤全对/全错组，避免无效梯度空耗算力。

### 7.3 一分钟诚实版口述话术（60–90 秒）

> 我做了一个面向 Ascend C 算子优化的 Agentic RL 架构设计与原型实现。因为算子开发需要经历“写代码—编译—对拍—测速”多轮长链路迭代，单纯 SFT 缺乏报错修复与调优灵活性，而轨迹级 GRPO 又很难把终局稀疏奖惩精确归因到中间步骤。
>
> 在方案与实现上，我基于 verl-agent 抽离了显式 Harness 与五工具强顺序状态机，通过静态规则拦截同名 aclnn 并抽象了本地模拟与黑盒 HTTP 双后端；针对算子代码连续空间无法精确匹配的问题，设计了五维可见状态哈希 Anchor 做 GiGPO 步骤级比较，并用 pairwise 碰撞率监控防止退化为 GRPO；同时设计了失败步梯度截断与前缀负优势单侧归零、两阶段 SFT→GiGPO 流水线，以及 GPU 训练与昇腾工具服务异构解耦、独立 Verifier 和系统故障隔离的工业级 Infra 方案。
>
> 在进度上我保持严格诚实：目前我在纯 CPU 环境下跑通了 3,648 个家族零重叠任务的 11 类不变量验收、3,072/192 SFT 种子轨迹和本地 HTTP 服务桩联调；而真实 `bisheng` 编译与 NPU 测速接入、云端 GPU 消融实测还在推进中。我也主动审计出了当前模拟器存在注释关键词漏洞、训练集缺 `hard` 算子、以及 `balance_batch` 与失败步步序假设冲突等实际问题，正在按工业规范逐项修补扩增。

---

## 8. 这套训练闭环和普通 Agent 工程有什么差别（面试收尾必答）

| 维度 | 普通 Agent 工程（Workflow / Prompt 编排） | 本项目 Agentic RL 闭环 |
| --- | --- | --- |
| **核心产物** | Prompt 模板 + 固定工作流 DAG + 工具 API | 可重置有状态环境 + 轨迹采样闭环 + 奖励模型/判定器 + 策略权重演化 |
| **优化方式** | 人工调 Prompt、手写规则兜底、模型本身参数冻结 | 多轮 Rollout 采样 + 组内相对优势（Episode + Step Anchor）+ PPO 参数更新 |
| **状态与动作** | 直接操作业务/编译系统，试错成本高、无状态隔离 | 可重置状态机（写代码作废旧结果、历史最优结算），支持同题多轨迹反事实比较 |
| **轨迹数据** | 仅作线上排障日志（Logging） | 轨迹即训练样本，必须记录 `response_mask`、`anchor`、`step_failed`、`uid`/`traj_uid` |
| **失败归因** | 人工看单次报错日志打补丁 | 通过 Anchor 步骤分组与失败步信用分配，区分前置有效推理、无效试探与系统故障 |
| **安全与防作弊** | 工具权限校验与人工审核 | 环境硬状态机 + 物理隔离 `oracle`/独立 Verifier + 分级奖励压制投机行为 |

**一句话总结**：普通 Agent 工程把大模型当成固定黑盒组件去编排流程；Agentic RL 则是通过有状态环境、可验证反馈与步骤级信用分配，**让策略模型本身在试错与反事实比较中学会多轮决策**。
