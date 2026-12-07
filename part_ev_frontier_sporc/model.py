"""Original architectures, with a zero-valued singleton DDP dependency only."""
import torch


def grammar_dependency(module,inputs,output):
    # A singleton scaffold has no internal-node/mode path. Give DDP explicit
    # zero gradients for those parameters, preserving the global Ranger clock.
    # There are no new parameters, random draws, auxiliary losses or nonzero
    # predictions. This hook runs inside the DDP-wrapped model forward.
    zeros=[p.reshape(-1)[0]*0 for name,p in module.named_parameters() if name.startswith('mod.shower_grammar.')]
    return output+torch.stack(zeros).sum()


class Adapter:
    def __init__(self,ctx):self.ctx=ctx;self.config=ctx.config
    def build_model(self,arm='candidate',*,seed=101,trim=True,use_amp=False,checkpointed=True):
        if arm not in self.config.COUNTS:raise ValueError('Unknown disposable/candidate arm')
        args=dict(seed=seed,trim=trim,use_amp=use_amp,checkpointed=checkpointed)
        if self.config.method=='grammar':args['backend']=self.ctx.backend
        model=self.ctx.source('model').build_model('control' if arm=='control' else self.config.source_arm,**args)
        if self.config.method=='grammar' and arm=='candidate':model.register_forward_hook(grammar_dependency)
        if sum(p.numel() for p in model.parameters())!=self.config.COUNTS[arm]:raise ValueError('Model capacity changed')
        return model
    def head_key(self,name):return self.ctx.source('model').head_key(name)
    def inventory(self,model):return self.ctx.source('model').inventory(model)
    def deployment(self):
        return dict(self.ctx.source('model').deployment(),execution='two_A100_SyncBatchNorm',
            grammar_zero_dependency=self.config.method=='grammar')
    def assert_clear(self,model):
        if self.config.method=='grammar' and hasattr(model.mod,'geometry_executor'):
            model.mod.geometry_executor.drain()
            if model.mod.geometry_executor.active is not None:raise ValueError('Live grammar scaffold')
        if getattr(model,'_state_pair_cache',None) is not None and model._state_pair_cache.stem is not None:
            raise ValueError('Live native pair cache')
        for block in model.mod.blocks:
            inner=block.attn.attention
            if block.attn._bias is not None or inner._relation_stem is not None or getattr(inner,'_frame_bank',None) is not None:
                raise ValueError('Bound attention/cache survived forward')
    @staticmethod
    def close(model):
        if hasattr(model.mod,'geometry_executor'):model.mod.geometry_executor.shutdown()
