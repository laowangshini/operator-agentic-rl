# 第八章使用的 verl-agent 训练核心

本目录保留算子 GiGPO 所需的轨迹采集、策略优化、模型工作进程和检查点导出代码。来源为 [verl-agent](https://github.com/langfengQ/verl-agent)，方法见 [GiGPO 论文](https://arxiv.org/abs/2505.10978)。版权及许可证见 `LICENSE` 与 `Notice.txt`。

运行从项目根目录的 `run.py` 进入。`training/native_adapter.py` 实现算子环境适配，启动器及 Ray 工作进程的初始化钩子将它注册到 `agent_system.environments.make_envs`。这里的 `EnvironmentManagerBase` 保留采集器所需的接口。

环境安装使用 `scripts/setup_gigpo.sh` 与固定依赖清单 `requirements-gpu.txt`。模型导出使用 `scripts/model_merger.py`。

这是面向本章实验的源码子集。其他上游任务及其浏览器、游戏和场景素材请从原项目获取。
