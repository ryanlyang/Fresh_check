"""Audit-only native allocation provenance; no tensor or gradient replacement."""
import math
from functools import lru_cache
import torch
from part_layerwise_screen.model import LayerwisePairs,BiasHeads
from part_ev_latent_forest.observations import PHASE

POLICY='registered_native_scopes_logits_ancestors_and_pair_output_view_v2'
MODULES={'mod.embed','mod.pair_embed','mod.norm','mod.fc'}|{
    'mod.'+group+'.'+str(i) for group,count in (('blocks',8),('cls_blocks',2)) for i in range(count)}


def native_bound(batch,particles):
    # Eight 8-channel bias maps plus the shared 64-channel EV stem. This is
    # the existing native layout, not an allowance for forest head tensors.
    return max(512*512,128*batch*particles*particles,batch*particles*512)


class NativeProvenance:
    def __init__(self,model):
        pair=model.mod.pair_embed
        if (type(pair) is not LayerwisePairs or type(pair.reference.embed) is not BiasHeads
                or pair.layers!=8 or pair.heads!=8 or not pair.with_ev
                or pair.reference.out_dim!=128 or len(pair.reference.embed.heads)!=8):
            raise ValueError('Shape accounting requires the unchanged all-eight native pair layout')
        if not callable(getattr(torch._C,'_current_autograd_node',None)):
            raise ValueError('Actual autograd-node provenance support required')
        if not callable(getattr(torch._C,'_is_alias_of',None)):
            raise ValueError('Actual tensor storage-alias provenance support required')
        self.model=model;self.handles=[];self.stack=[];self.geometry=None
        self.shapes=set();self.nodes={};self.head_active=False
        self.pair_output=None;self.pair_views=[]

    def install(self):
        modules=dict(self.model.named_modules())
        for name in sorted(MODULES):
            module=modules[name]
            def before(_m,args,key=name):
                if self.head_active or PHASE.get()=='recompute':
                    raise ValueError('Relational head entered a retained native module')
                if key=='mod.embed':
                    x=args[0]
                    if x.ndim!=3 or x.shape[1]!=17:raise ValueError('Native embedding input layout changed')
                    self.geometry=(x.shape[0],x.shape[2]);self.shapes.add(self.geometry)
                if self.geometry is None:raise ValueError('Missing actual native input geometry')
                self.stack.append((key,self.geometry))
            def after(_m,_args,_out,key=name):
                if not self.stack or self.stack.pop()[0]!=key:raise ValueError('Native allocation scope mismatch')
            self.handles.append(module.register_forward_pre_hook(before))
            self.handles.append(module.register_forward_hook(after,always_call=True))
        self.handles.append(self.model.mod.fc.register_forward_hook(self.capture_graph))
        self.handles.append(self.model.mod.pair_embed.register_forward_hook(self.capture_pair_output))
        if hasattr(self.model.mod,'latent_forest'):
            head=self.model.mod.latent_forest
            def head_before(_m,_args):
                if self.stack or self.head_active:raise ValueError('Native/head allocation scope overlap')
                self.head_active=True
            def head_after(_m,_args,_out):self.head_active=False
            self.handles.append(head.register_forward_pre_hook(head_before))
            self.handles.append(head.register_forward_hook(head_after,always_call=True))

    def capture_pair_output(self,_module,_args,output):
        batch,particles=self.geometry
        if not isinstance(output,torch.Tensor) or tuple(output.shape)!=(batch,8,particles,particles):
            raise ValueError('Native eight-head pair output layout changed')
        self.pair_output=output

    def capture_graph(self,_module,_args,logits):
        # The audited source computes these native logits before calling the
        # new head. Their ancestors identify native backward operations even
        # after forward module scopes have closed, including native recompute.
        pending=[logits.grad_fn]
        while pending:
            node=pending.pop()
            if node is None or node in self.nodes:continue
            self.nodes[node]=self.geometry
            pending.extend(parent for parent,_ in node.next_functions)

    def classify(self,phase,*,operator=None,args=(),result=None):
        # Relational checkpoint regions always retain the original strict bound.
        if phase=='recompute':return None
        if self.stack:
            module,(batch,particles)=self.stack[-1]
            return dict(provenance='registered_native_module',module=module,batch=batch,particles=particles)
        node=torch._C._current_autograd_node()
        if node in self.nodes:
            batch,particles=self.nodes[node]
            return dict(provenance='native_logits_ancestor',module='mod.fc',node=node.name(),batch=batch,particles=particles)
        # The backbone calls pair_embed(...).view(-1,N,N) after that module's
        # forward hooks have closed. Attribute only this exact output object's
        # exact aliasing view, never a tensor accepted merely by shape or size.
        if (phase=='forward' and not self.head_active and self.pair_output is not None
                and str(operator)=='aten.view.default' and args and args[0] is self.pair_output):
            batch,particles=self.geometry
            if (not isinstance(result,torch.Tensor) or tuple(result.shape)!=(8*batch,particles,particles)
                    or result.dtype!=self.pair_output.dtype
                    or not torch._C._is_alias_of(self.pair_output,result)):
                raise ValueError('Native pair output view lost its exact shape/dtype/storage identity')
            origin=dict(provenance='native_pair_output_view',module='mod.pair_embed',batch=batch,particles=particles,
                source_shape=[batch,8,particles,particles],input_identity_exact=True,storage_alias_exact=True,phase=phase)
            self.pair_views.append(dict(elements=result.numel(),shape=list(result.shape),operator=str(operator),dtype=str(result.dtype),**origin))
            return origin
        return None

    def close(self):
        for handle in self.handles:handle.remove()
        self.handles.clear();self.nodes.clear();self.stack.clear();self.head_active=False;self.pair_output=None


def validate_pair_view(witness,geometries):
    batch=witness.get('batch');particles=witness.get('particles')
    if (type(batch) is not int or type(particles) is not int or (batch,particles) not in geometries
            or witness.get('provenance')!='native_pair_output_view' or witness.get('module')!='mod.pair_embed'
            or witness.get('phase')!='forward' or witness.get('operator')!='aten.view.default'
            or witness.get('dtype') not in ('torch.float16','torch.float32')
            or witness.get('shape')!=[batch*8,particles,particles]
            or witness.get('source_shape')!=[batch,8,particles,particles]
            or witness.get('input_identity_exact') is not True or witness.get('storage_alias_exact') is not True
            or not valid_tensor(witness) or witness['elements']>native_bound(batch,particles)):
        raise ValueError('Unauthenticated native pair output view')


def validate(row,geometries):
    if not geometries or any(type(b) is not int or type(n) is not int or not 1<=b<=512 or not 1<=n<=128 for b,n in geometries):
        raise ValueError('Invalid actual native allocation geometry')
    if row.get('shape_accounting')!=POLICY:raise ValueError('Missing native/head allocation provenance policy')
    if row.get('native_shapes')!=[list(s) for s in sorted(geometries)]:raise ValueError('Native geometry differs from actual forest banks')
    views=row.get('native_pair_views')
    if not isinstance(views,list) or not views:raise ValueError('Missing exact native pair output view evidence')
    for witness in views:
        if not isinstance(witness,dict):raise ValueError('Malformed native pair output view evidence')
        validate_pair_view(witness,geometries)
    if {(w['batch'],w['particles']) for w in views}!=geometries:raise ValueError('Incomplete native pair view geometry coverage')
    for phase,witness in row.get('native_largest',{}).items():
        if (phase not in ('forward','backward') or type(witness.get('batch')) is not int or type(witness.get('particles')) is not int
                or (witness.get('batch'),witness.get('particles')) not in geometries
                or witness.get('module') not in MODULES
                or witness.get('provenance') not in ('registered_native_module','native_logits_ancestor','native_pair_output_view')
                or witness.get('provenance')=='native_logits_ancestor' and (phase!='backward' or witness['module']!='mod.fc' or not witness.get('node'))):
            raise ValueError('Unauthenticated native allocation provenance')
        if witness['provenance']=='native_pair_output_view':
            validate_pair_view(witness,geometries)
            if phase!='forward' or witness not in views:raise ValueError('Unrecorded native pair output view maximum')
        if (not valid_tensor(witness) or witness['elements']>native_bound(witness['batch'],witness['particles'])):
            raise ValueError('Native allocation exceeds its existing layout bound: '+str(dict(witness,phase=phase,reason=tensor_issue(witness))))
    if not row.get('native_largest',{}).get('forward'):raise ValueError('Missing observed native allocation inventory')
    whole=row.get('whole_model_largest',{})
    if not whole.get('forward'):raise ValueError('Missing whole-model allocation inventory')
    for phase,witness in whole.items():
        if (phase not in ('forward','backward','recompute') or not valid_tensor(witness)):
            raise ValueError('Malformed whole-model allocation witness: '+str(dict(witness,phase=phase,reason=tensor_issue(witness))))
        components=[records[phase] for records in (row['largest'],row['native_largest']) if phase in records]
        storage=row.get('gradient_storage',{}).get(phase,{})
        sizes=[int(key.rsplit(':',1)[1]) for key in storage]
        maximum=max([v['elements'] for v in components]+sizes,default=0)
        matches=any(all(witness[k]==v.get(k) for k in ('elements','shape','operator','dtype')) for v in components)
        bucket=(witness['shape']==[witness['elements']] and witness['dtype']=='torch.float32'
            and witness['operator']+':'+str(witness['elements']) in storage)
        if witness['elements']!=maximum or not (matches or bucket):
            raise ValueError('Whole-model maximum disagrees with native/head/bucket accounting')
    if not (set(row['largest'])|set(row['native_largest'])|set(row.get('gradient_storage',{})))<=set(whole):
        raise ValueError('Incomplete whole-model allocation phase coverage')


def valid_tensor(witness):
    return tensor_issue(witness) is None


def tensor_issue(witness):
    """Structural metadata, independent of the model's unchanged dtype gates.

    Allocation observations include scalar tensors, integer/byte work buffers
    and registered operators outside aten. None is a neural precision waiver.
    """
    if not isinstance(witness,dict):return 'record_is_not_a_mapping'
    shape=witness.get('shape')
    if not isinstance(shape,list) or any(type(n) is not int or n<1 for n in shape):return 'invalid_shape'
    if type(witness.get('elements')) is not int or witness['elements']<1 or witness['elements']!=math.prod(shape):return 'shape_element_count_mismatch'
    dtype=witness.get('dtype')
    if not isinstance(dtype,str) or not registered_dtype(dtype):return 'unregistered_tensor_dtype'
    operator=witness.get('operator')
    if not isinstance(operator,str) or not registered_operator(operator):return 'unregistered_tensor_operator'
    return None


@lru_cache(maxsize=128)
def registered_dtype(name):
    if not name.startswith('torch.'):return False
    value=getattr(torch,name[len('torch.'):],None)
    return isinstance(value,torch.dtype) and str(value)==name


@lru_cache(maxsize=256)
def registered_operator(name):
    parts=name.split('.')
    if len(parts)!=3:return False
    try:
        namespace,packet,overload=parts
        value=getattr(getattr(getattr(torch.ops,namespace),packet),overload)
        return isinstance(value,torch._ops.OpOverload) and str(value)==name
    except (AttributeError,RuntimeError):return False
