"""Import the unchanged mathematics and replace BN execution only in new ports."""
from importlib import import_module
from .normalization import convert

def api(package):
    C=import_module(package+'.config');source=import_module(C.SOURCE_PACKAGE+'.model')
    def build_model(architecture='candidate',*,seed=101,trim=True,checkpointed=True):
        import torch
        # Native FP32 orthogonal initialization can differ bitwise with the
        # CPU execution width. Preparation, review and GPU workers must all
        # construct the unchanged initializer under the declared port width.
        torch.set_num_threads(C.PLATFORM['threads'])
        model=source.build_model(architecture,seed=seed,trim=trim,checkpointed=checkpointed)
        convert(model)
        if sum(p.numel() for p in model.parameters())!=C.COUNTS[architecture]:raise ValueError('Port changed architecture capacity')
        return model
    def deployment():return dict(source.deployment(),execution=C.SCIENCE['execution'],normalization=C.SCIENCE['normalization'],world_size=2)
    def close(model):
        cache=getattr(model,'_state_pair_cache',None)
        if cache is not None:cache.clear()
        pair=getattr(getattr(model,'mod',None),'pair_embed',None)
        if pair is not None and hasattr(pair,'clear'):pair.clear()
    return dict(build_model=build_model,inventory=source.inventory,deployment=deployment,close=close)
