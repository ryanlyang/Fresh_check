"""Single-pass native need_weights=True arithmetic; no second attention call.

Pinned to PyTorch's packed self-attention path (audited 2.5/2.12 functional.py).
Preparation records actual function identities; workers recheck them and the
benchmark compares this primitive with the deployed torch MHA, including AMP.
"""
import ast
import hashlib
import inspect
import math
import textwrap
import torch
from torch.nn import functional as F
from .scopes import scope
from .precision import observe

AUDITED_ARITHMETIC='3d720e9d68ffd917259123040b3f2e8c3aa38b9056c88592a3cc370ca665fd4b'

def arithmetic_fingerprint(source):
    """Ignore only renamed shape locals and non-arithmetic guards/deletions.

    These are the documented 2.5 -> 2.12 source differences. Every arithmetic,
    mask, dropout and output operation in the need_weights branch stays pinned.
    """
    tree=ast.parse(textwrap.dedent(source))
    branch=next(n for n in ast.walk(tree) if isinstance(n,ast.If)
        and isinstance(n.test,ast.Name) and n.test.id=='need_weights')
    class Canonical(ast.NodeTransformer):
        def visit_Name(self,node):
            node.id={'_B':'B','_Nt':'Nt'}.get(node.id,node.id);return node
        def visit_Assert(self,node):return None
        def visit_Delete(self,node):return None
        def visit_If(self,node):
            condition=ast.unparse(node.test)
            if 'is_causal' in condition or 'torch.jit.is_scripting' in condition:return None
            return self.generic_visit(node)
    body=Canonical().visit(ast.Module(body=branch.body,type_ignores=[]))
    return hashlib.sha256(ast.dump(body,include_attributes=False).encode()).hexdigest()

def source_identity():
    result={}
    for name in ('multi_head_attention_forward','_in_projection_packed','_canonical_mask'):
        source=textwrap.dedent(inspect.getsource(getattr(F,name)))
        tree=ast.parse(source)
        # Reject alternate functional paths instead of trusting an arbitrary
        # torch version string. Numerical/device proofs remain mandatory.
        if name=='multi_head_attention_forward':
            actual=arithmetic_fingerprint(source)
            if actual!=AUDITED_ARITHMETIC:raise ValueError('Unsupported native attention arithmetic; review source before queuing')
            branch=next((n for n in ast.walk(tree) if isinstance(n,ast.If)
                and isinstance(n.test,ast.Name) and n.test.id=='need_weights'),None)
            if branch is None:raise ValueError('Unsupported native MHA need_weights path')
            calls=[ast.unparse(n.func) for n in ast.walk(branch) if isinstance(n,ast.Call)]
            for call in ('torch.baddbmm','torch.bmm','softmax','dropout','linear'):
                if call not in calls:raise ValueError('Native attention arithmetic changed: '+call)
        result[name]=hashlib.sha256(source.encode()).hexdigest()
    result['torch']=torch.__version__
    return result

def project(mha,query,key,value,key_padding_mask,attn_mask,valid):
    n,b,e=query.shape;h=mha.num_heads;d=e//h
    if (query is not key or key is not value or e!=128 or h!=8 or d!=16
            or mha.batch_first or not mha._qkv_same_embed_dim or mha.bias_k is not None
            or mha.bias_v is not None or mha.add_zero_attn):
        raise ValueError('Only pinned native dense packed self-attention is supported')
    if valid.shape!=(b,n) or valid.dtype!=torch.bool:raise ValueError('Malformed valid mask')
    if key_padding_mask is not None:
        if key_padding_mask.shape!=(b,n):raise ValueError('Malformed padding mask')
        # Native pair binding supplies this same mask. Avoid a device-to-host
        # synchronization in every attention block; raw mask checks run once.
    with scope('packed_projection'):
        q,k,v=F._in_projection_packed(query,key,value,mha.in_proj_weight,mha.in_proj_bias)
        q=q.view(n,b*h,d).transpose(0,1)
        k=k.view(n,b*h,d).transpose(0,1)
        v=v.view(n,b*h,d).transpose(0,1)
    with scope('mask_score'):
        other=attn_mask.dtype if attn_mask is not None else None
        padding=F._canonical_mask(key_padding_mask,'key_padding_mask',other,'attn_mask',query.dtype)
        mask=F._canonical_mask(attn_mask,'attn_mask',None,'',query.dtype,check_other=False)
        if mask is not None:
            if mask.dim()==2 and mask.shape==(n,n):mask=mask.unsqueeze(0)
            elif mask.dim()!=3 or mask.shape!=(b*h,n,n):raise ValueError('Dense bias shape changed')
        if padding is not None:
            padding=padding.view(b,1,1,n).expand(-1,h,-1,-1).reshape(b*h,1,n)
            mask=padding if mask is None else mask+padding
        scaled=q*math.sqrt(1./float(d))
        scores=torch.bmm(scaled,k.transpose(-2,-1)) if mask is None else torch.baddbmm(mask,scaled,k.transpose(-2,-1))
    with scope('native_softmax'):
        p0=F.softmax(scores,dim=-1)
        observe('native_P0',p0)
    return scores.view(b,h,n,n),p0.view(b,h,n,n),v

def dropout(mixed,mha):
    # One complete B*H tensor, exactly the native shape/order and native RNG.
    b,h,n,_=mixed.shape
    with scope('dropout'):
        flat=mixed.contiguous().view(b*h,n,n)
        weights=F.dropout(flat,p=mha.dropout) if mha.training and mha.dropout>0 else flat
        observe('dropout',weights)
        return weights.view(b,h,n,n)

def ordinary(weights,v,mha):
    b,h,n,_=weights.shape
    with scope('ordinary_value'):
        out=torch.bmm(weights.view(b*h,n,n),v)
        out=out.transpose(0,1).contiguous().view(n*b,128)
        out=F.linear(out,mha.out_proj.weight,mha.out_proj.bias)
        return out.view(n,b,128)
