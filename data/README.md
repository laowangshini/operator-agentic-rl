# 数据目录说明

本目录不提交生成后的数据文件。运行下面两条命令即可在本地重新生成：

```bash
# 1) 生成算子任务数据：data/operator-v3/{train,dev,test}.jsonl + manifest.json
python3 environment/prepare_data.py --output data/operator-v3

# 2) 生成 Agentic SFT 种子轨迹：data/operator-sft/{train,dev}.jsonl + manifest.json
#    （在 GPU 环境中可追加 --parquet 生成 MultiTurnSFTDataset 需要的 parquet）
python3 scripts/prepare_sft_data.py --data data/operator-v3 --output data/operator-sft
```

当前参考实现的算子任务按公开算子家族在本地确定性构造：

| split | 任务数 | 算子家族 |
| --- | ---: | --- |
| train | 3072 | add、mul、relu、reduce_sum、reduce_max、softmax |
| dev | 192 | sigmoid、gelu、layernorm |
| test | 384 | fused_add_rmsnorm、matmul_bias_relu、flash_attention |

说明：

- 这是按 CANN Bench / ops-math 风格本地构造的参考任务集，不是 CANN Bench 官方原始数据；
- 训练、开发、测试按算子家族零重叠切分；
- 隐藏测试用例只保存在每个任务的 `oracle` 字段，不进入模型观察；
- 生成的 `data/operator-v3/` 与 `data/operator-sft/` 已被 `.gitignore` 忽略。
