"""Original architectures and coordinated head failures, without new parameters."""
import torch


def coordinate_head(ctx,head):
    # In tracking the head runs at H6, before later SyncBN collectives. A local
    # fit error must reach both ranks BEFORE either enters H7. This guard has
    # no mathematical, gradient, state-dict, RNG or parameter-count effect.
    native_forward=head.forward
    def coordinated(*args,**kwargs):
        import torch.distributed as dist
        # Root-only validation runs eval while peers heartbeat in root_call;
        # it must NOT enter training-only head collectives.
        if not head.training or not dist.is_initialized():return native_forward(*args,**kwargs)
        if dist.get_world_size()!=2:raise ValueError('Exactly two training ranks required')
        return ctx.runtime.all_call(lambda:native_forward(*args,**kwargs),2)
    coordinated._sporc_head_guard=True
    head.forward=coordinated


class Adapter:
    def __init__(self,ctx):self.ctx=ctx;self.config=ctx.config
    def build_model(self,arm='candidate',*,seed=101,trim=True,use_amp=False,checkpointed=True):
        if arm not in self.config.COUNTS:raise ValueError('Unknown disposable/candidate arm')
        args=dict(seed=seed,trim=trim,use_amp=use_amp,checkpointed=checkpointed)
        model=self.ctx.source('model').build_model('control' if arm=='control' else self.config.source_arm,**args)
        if arm=='candidate':
            name={'origin':'origin_tracking','radiation':'radiation','covariance':'covariance'}[self.config.method]
            coordinate_head(self.ctx,getattr(model.mod,name))
        if sum(p.numel() for p in model.parameters())!=self.config.COUNTS[arm]:raise ValueError('Model capacity changed')
        return model
    def head_key(self,name):return self.ctx.source('model').head_key(name)
    def inventory(self,model):return self.ctx.source('model').inventory(model)
    def deployment(self):
        return dict(self.ctx.source('model').deployment(),execution='two_A100_SyncBatchNorm',
            coordinated_head_failure=True)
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
        # Release the per-instance forward closure (and its bound-method cycle)
        # as soon as a disposable model is retired, not at a future GC cycle.
        for module in model.modules():
            forward=module.__dict__.get('forward')
            if getattr(forward,'_sporc_head_guard',False):del module.__dict__['forward']
        if hasattr(model.mod,'geometry_executor'):model.mod.geometry_executor.shutdown()
