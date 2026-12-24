"""New scoped context, leaving all original port globals and runtime untouched."""
from functools import cached_property
from types import SimpleNamespace
import re
from . import model,health
from .policy import arm_name,MODES,POLICY_SHA256

class ProgramCodec:
    """Same payload codec, with the diagnostic's non-tensor program bound too."""
    def __init__(self,native,mode,checks,authority):
        self.native=native;self.mode=mode;self.checks=checks;self.authority=authority
    def __getattr__(self,name):return getattr(self.native,name)
    def require(self,base,authority):
        outer,inner=MODES[self.mode]
        if (authority!=self.authority or base.checkpointed!=outer
            or next(base.parameters()).is_cuda and self.authority['request_sha256'] is None):
            raise ValueError('Checkpoint execution program/authority changed')
        if self.mode=='nested':
            if any(isinstance(s,model.TilePolicyStage) for s in base.stages):raise ValueError('Nested program changed')
        elif any(not isinstance(s,model.TilePolicyStage) or s.tile_checkpointed!=inner for s in base.stages):
            raise ValueError('Checkpoint tile program changed')
    def snapshot(self,base,opt,scaler,state,authority,**kwargs):
        self.require(base,authority);return self.native.snapshot(base,opt,scaler,state,authority,**kwargs)
    def restore(self,row,base,opt,scaler,authority,**kwargs):
        self.require(base,authority);return self.native.restore(row,base,opt,scaler,authority,**kwargs)
    def validate_payload(self,row,base,authority,**kwargs):
        self.require(base,authority);return self.native.validate_payload(row,base,authority,**kwargs)
    def exact_loaded(self,row,base,opt,scaler,state,authority,*args,**kwargs):
        self.require(base,authority);return self.native.exact_loaded(row,base,opt,scaler,state,authority,*args,**kwargs)

class ExecutionContext:
    def __init__(self,original,mode,checks,*,request_sha256=None):
        arm_name(mode,checks)
        if request_sha256 is not None and not re.fullmatch('[0-9a-f]{64}',request_sha256):
            raise ValueError('Exact diagnostic request digest required')
        self.original=original;self.mode=mode;self.checks=checks;self.request_sha256=request_sha256
        self.model=model.api(original.model,mode)
    def __getattr__(self,name):return getattr(self.original,name)
    @property
    def authority(self):
        return dict(diagnostic='axial_speed_continuation_v1',mode=self.mode,health=self.checks,
            policy_sha256=POLICY_SHA256,request_sha256=self.request_sha256)
    def source(self,name):
        original=self.original.source(name)
        if name=='runtime' and self.checks=='batched':
            return SimpleNamespace(**dict(vars(original),finite_state=health.finite_state))
        return original
    @cached_property
    def runtime(self):
        return self.original.port('runtime').create(self)
    @cached_property
    def restart(self):return ProgramCodec(self.original.port('restart').create(self),self.mode,self.checks,self.authority)
