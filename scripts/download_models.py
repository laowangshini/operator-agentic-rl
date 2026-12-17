"""下载并校验固定版本算子底模（Qwen3-4B-Instruct-2507）。

当前算子参考实现没有公开训练后权重；训练完成后请使用本地 checkpoint 或 export。
示例：
  python3 scripts/download_models.py operator --source modelscope --output models/operator-base
"""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=['operator'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', choices=('huggingface', 'modelscope'), default='huggingface')
    parser.add_argument('--trained', action='store_true',
                        help='保留参数以兼容旧命令；算子版当前没有公开训练后模型')
    args = parser.parse_args()
    if args.trained:
        parser.error('算子版当前没有公开训练后模型；请先自行训练，再用 run.py export 导出本地检查点。')
    specs = json.loads((Path(__file__).parent / 'models.required.json').read_text(encoding='utf8'))
    spec = specs[args.model]
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = args.output / 'download-source.json'
    if receipt.exists() and json.loads(receipt.read_text(encoding='utf-8')) != spec:
        parser.error('This directory belongs to another model revision; choose a new directory.')
    if not receipt.exists() and any(args.output.iterdir()):
        parser.error('Use an empty directory or resume a download made by this script.')
    receipt.write_text(json.dumps(spec, indent=2), encoding='utf8')
    if args.source == 'modelscope':
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from model_assets import download_base_modelscope
        download_base_modelscope(spec, args.output)
    else:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=spec['repo'], revision=spec['revision'], local_dir=args.output)
    assert (args.output / 'config.json').is_file(), 'Download incomplete'
    print(json.dumps({'model': spec, 'directory': str(args.output.resolve())}, indent=2))


if __name__ == '__main__':
    main()
