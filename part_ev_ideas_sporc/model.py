"""Build the original model unchanged; distributed conversion belongs to runtime."""
from contextlib import contextmanager
from importlib import import_module


class Adapter:
    def __init__(self,config):self.config=config

    def build_model(self,arm='candidate',*,seed=101,trim=True,use_amp=False,checkpointed=True):
        if arm not in self.config.COUNTS:raise ValueError('Unknown SPORC architecture')
        if arm=='control':
            from part_ev_state_compare.model import build_model
            model=build_model('state_layerwise',seed=seed,trim=trim,use_amp=use_amp)
        else:
            source=import_module(self.config.source_package+'.model')
            model=source.build_model(self.config.source_arm,seed=seed,trim=trim,use_amp=use_amp,checkpointed=checkpointed)
        if sum(p.numel() for p in model.parameters())!=self.config.COUNTS[arm]:
            raise ValueError('SPORC adapter changed model capacity')
        return model

    def head_key(self,name):return import_module(self.config.source_package+'.model').head_key(name)

    @staticmethod
    def inventory(model):return {n:dict(shape=list(p.shape),parameters=p.numel()) for n,p in model.named_parameters()}

    def deployment(self,arm):
        return dict(schema='ideas_sporc_deployment_v1',method=self.config.method,architecture=arm,
            parameters=self.config.COUNTS[arm],science=self.config.SCIENCE,whole_model=True,
            normalization='two_A100_SyncBatchNorm',independent_test=False)

    @contextmanager
    def native_identity(self):
        if self.config.method!='transport':yield;return
        from part_ev_transport.observations import NATIVE
        token=NATIVE.set(True)
        try:yield
        finally:NATIVE.reset(token)
