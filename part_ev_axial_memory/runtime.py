"""Per-execution context and full-state authority, without patching old globals."""
from functools import cached_property
from . import model,policy as K

class ProgramCodec:
    def __init__(self,native,mode,authority):self.native=native;self.mode=mode;self.authority=authority
    def __getattr__(self,name):return getattr(self.native,name)
    def require(self,base,authority):
        if authority!=self.authority or next(base.parameters()).is_cuda and authority['request_sha256'] is None:raise ValueError('Execution/request authority changed')
        if self.mode==K.REFERENCE:
            if not base.checkpointed or any(isinstance(s,model.TilePolicyStage) for s in base.stages):raise ValueError('Original reference program changed')
        elif base.checkpointed or [getattr(s,'tile_checkpointed',None) for s in base.stages]!=list(K.MODES[self.mode]):raise ValueError('Fixed stage checkpoint mask changed')
    def snapshot(self,base,opt,scaler,state,authority,**kw):self.require(base,authority);return self.native.snapshot(base,opt,scaler,state,authority,**kw)
    def restore(self,row,base,opt,scaler,authority,**kw):self.require(base,authority);return self.native.restore(row,base,opt,scaler,authority,**kw)
    def validate_payload(self,row,base,authority,**kw):self.require(base,authority);return self.native.validate_payload(row,base,authority,**kw)
    def exact_loaded(self,row,base,opt,scaler,state,authority,*args,**kw):self.require(base,authority);return self.native.exact_loaded(row,base,opt,scaler,state,authority,*args,**kw)

class ExecutionContext:
    def __init__(self,original,mode,checks='legacy',*,request_sha256=None):
        if mode not in (*K.MODES,K.REFERENCE) or checks!='legacy':raise ValueError('Fixed original health checks required')
        if request_sha256 is not None and (len(request_sha256)!=64 or any(c not in '0123456789abcdef' for c in request_sha256)):raise ValueError('Exact request digest required')
        self.original=original;self.mode=mode;self.checks=checks;self.request_sha256=request_sha256
        self.model=model.api(original.model,mode)
    def __getattr__(self,name):return getattr(self.original,name)
    def source(self,name):return self.original.source(name)
    @property
    def authority(self):return dict(diagnostic=K.SCHEMA,mode=self.mode,checkpoint_mask=None if self.mode==K.REFERENCE else list(K.MODES[self.mode]),health='legacy',policy_sha256=K.POLICY_SHA256,request_sha256=self.request_sha256)
    @cached_property
    def runtime(self):return self.original.port('runtime').create(self)
    @cached_property
    def restart(self):return ProgramCodec(self.original.port('restart').create(self),self.mode,self.authority)

def validate_precision(c,row,dtype,inventory,mode):
    # Retain every original forward dtype/inventory rule. The old final rule
    # requires checkpoint recomputation, which must instead be absent in eager.
    c.source('precision').validate(row,dtype,inventory=inventory,backward=False)
    ops=row['functional']
    if not any(k.startswith('backward:') for k in ops):raise ValueError('Actual backward work unobserved')
    observed=any(k.startswith('backward:axial.qk:') for k in ops)
    expected=mode==K.REFERENCE or any(K.MODES[mode])
    if observed!=expected:raise ValueError('Observed recomputation differs from checkpoint schedule')
