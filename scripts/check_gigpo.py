"""检查固定版 GiGPO 环境。--gpu 额外做一次小注意力计算。"""
import argparse
import importlib
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    expected = {'torch': '2.8.0', 'vllm': '0.11.0', 'transformers': '4.57.3',
                'flash-attn': '2.7.4.post1', 'ray': '2.50.0', 'tensordict': '0.10.0'}
    versions = {name: metadata.version(name) for name in expected}
    assert sys.version_info[:2] == (3, 12), 'Use Python 3.12'
    assert all(versions[k].split('+')[0] == v for k, v in expected.items()), versions
    # Put the local fork first instead of importing another installed verl.
    source = Path(__file__).resolve().parents[1] / 'reference/verl-agent'
    sys.path.insert(0, str(source))
    for name in ('torch', 'vllm', 'flash_attn', 'ray', 'tensordict', 'verl'):
        importlib.import_module(name)
    import verl
    import torch
    assert Path(verl.__file__).resolve().is_relative_to(source.resolve()), verl.__file__
    assert torch.version.cuda == '12.8', torch.version.cuda
    result = {'versions': versions, 'cuda': torch.version.cuda,
              'training_source': str(source), 'gpu_check': 'not_requested'}
    if args.gpu:
        assert torch.cuda.is_available(), 'CUDA device unavailable'
        from flash_attn import flash_attn_func
        q = torch.randn(1, 16, 2, 64, device='cuda', dtype=torch.bfloat16)
        with torch.no_grad():
            actual = flash_attn_func(q, q, q, causal=False)
            reference = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2)).transpose(1, 2)
        torch.testing.assert_close(actual, reference, atol=0.03, rtol=0.03)
        result['gpu_check'] = 'attention_matches_reference'
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
