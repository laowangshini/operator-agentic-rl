"""Keep vLLM 0.11 sampling mode consistent across validation and training.

The pinned upstream mutates SamplingParams.temperature in a context manager.
vLLM caches sampling_type: the first greedy validation can otherwise make later
temperature=1 training greedy too. The GiGPO objective is not changed here.
"""
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import time

def install():
    if importlib.metadata.version('vllm')!='0.11.0':
        raise RuntimeError('Revalidate sampling compatibility for this vLLM version')
    from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout
    if getattr(vLLMRollout.update_sampling_params,'_operator_sampling_cache_safe',False):return

    @contextmanager
    def update_sampling_params(self,**kwargs):
        params=self.sampling_params
        old={key:getattr(params,key) for key in kwargs if hasattr(params,key)}
        try:
            for key in old:setattr(params,key,kwargs[key])
            params.__dict__.pop('sampling_type',None)
            if os.environ.get('OPERATOR_TRACE_DIR'):
                folder=Path(os.environ['OPERATOR_TRACE_DIR'])/'runtime'
                folder.mkdir(parents=True,exist_ok=True)
                event={'time':time.time(),'temperature':params.temperature,
                       'sampling_type':params.sampling_type.name,'n':params.n}
                with (folder/f'sampling-{os.getpid()}.jsonl').open('a') as stream:
                    stream.write(json.dumps(event)+'\n')
            yield
        finally:
            for key,value in old.items():setattr(params,key,value)
            params.__dict__.pop('sampling_type',None)

    update_sampling_params._operator_sampling_cache_safe=True
    vLLMRollout.update_sampling_params=update_sampling_params

def verify():
    from types import SimpleNamespace
    from vllm import SamplingParams
    from vllm.sampling_params import SamplingType
    install()
    from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout
    worker=SimpleNamespace(sampling_params=SamplingParams(temperature=1.0))
    with vLLMRollout.update_sampling_params(worker,temperature=0.0,n=1):
        assert worker.sampling_params.sampling_type==SamplingType.GREEDY
    assert worker.sampling_params.temperature==1.0
    assert worker.sampling_params.sampling_type==SamplingType.RANDOM
    try:
        with vLLMRollout.update_sampling_params(worker,temperature=0.0):
            assert worker.sampling_params.sampling_type==SamplingType.GREEDY
            raise ValueError('exercise cleanup')
    except ValueError:pass
    assert worker.sampling_params.sampling_type==SamplingType.RANDOM
    return {'greedy_validation':True,'random_training_restored':True,'exception_restores_mode':True}

if __name__=='__main__':
    import json
    print(json.dumps(verify()))
