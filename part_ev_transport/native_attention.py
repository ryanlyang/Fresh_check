"""Single-pass native need_weights=True arithmetic; no second attention call.

Pinned to PyTorch's packed self-attention path (audited 2.5/2.12/2.13 forms).
Preparation records actual function identities; workers recheck them and the
benchmark compares this primitive with the deployed torch MHA, including AMP.
"""
import ast
import hashlib
import inspect
import json
import math
import textwrap
import torch
from torch.nn import functional as F
from .scopes import scope
from .precision import observe

ARITHMETIC_ENCODING='native_mha_ast_json_v1'
AUDITED_ARITHMETIC='bd0dd313ec2a9b61bdc1fb28597f331b9d3d2c92b6dbca5b9026d008065a8240'

def structural_ast(node):
    """Stable semantic fields, not Python-version-dependent ast.dump output.

    Keep empty lists and field order explicitly; omit optional None fields.
    Source locations are not AST fields and never enter this encoding. The
    representation therefore agrees on Python 3.10 and 3.14 without accepting
    an additional arithmetic variant or changing a single tensor operation.
    """
    if isinstance(node,ast.AST):
        return [type(node).__name__,[[name,structural_ast(value)]
            for name,value in ast.iter_fields(node) if value is not None]]
    if isinstance(node,list):return [structural_ast(value) for value in node]
    if node is None or isinstance(node,(str,int,float,bool)):return node
    raise ValueError('Unsupported native attention AST value: '+type(node).__name__)

def arithmetic_fingerprint(source):
    """Normalize only audited source spelling/layout and guards/deletions.

    The 2.13 dense output fold uses reshape in place of contiguous().view().
    Only that exact assignment is equivalent here: same transpose, output
    name, dimensions and C-order elements before linear; no inplace consumer.
    Every arithmetic, mask, dropout and output operation stays pinned.
    """
    tree=ast.parse(textwrap.dedent(source))
    branch=next((n for n in ast.walk(tree) if isinstance(n,ast.If)
        and isinstance(n.test,ast.Name) and n.test.id=='need_weights'),None)
    if branch is None:raise ValueError('Unsupported native MHA need_weights path')
    causal=structural_ast(ast.parse('is_causal and attn_mask is None',mode='eval').body)
    reshape_fold='attn_output = attn_output.transpose(0, 1).reshape(tgt_len * bsz, embed_dim)'
    contiguous_fold='attn_output = attn_output.transpose(0, 1).contiguous().view(tgt_len * bsz, embed_dim)'
    reshape_assignment=structural_ast(ast.parse(reshape_fold).body[0])
    class Canonical(ast.NodeTransformer):
        def visit_Assign(self,node):
            # Do not generalize reshape/view replacement: different axes,
            # shapes, targets or extra operations must still fail admission.
            if structural_ast(node)==reshape_assignment:
                return ast.copy_location(ast.parse(contiguous_fold).body[0],node)
            return self.generic_visit(node)
        def visit_Name(self,node):
            node.id={'_B':'B','_Nt':'Nt'}.get(node.id,node.id);return node
        def visit_Assert(self,node):
            if (isinstance(node.test,ast.UnaryOp) and isinstance(node.test.op,ast.Not)
                    and structural_ast(node.test.operand)==causal):return None
            return self.generic_visit(node)
        def visit_Delete(self,node):return None
        def visit_If(self,node):
            condition=ast.unparse(node.test)
            if (not node.orelse and structural_ast(node.test)==causal
                    and len(node.body)==1 and isinstance(node.body[0],ast.Raise)):return None
            if (condition=='not torch.jit.is_scripting()' and not node.orelse
                    and all(isinstance(stmt,ast.Delete) for stmt in node.body)):return None
            return self.generic_visit(node)
    body=Canonical().visit(ast.Module(body=branch.body,type_ignores=[]))
    payload=[ARITHMETIC_ENCODING,structural_ast(body)]
    encoded=json.dumps(payload,ensure_ascii=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(encoded.encode('ascii')).hexdigest()

def source_identity():
    result={}
    for name in ('multi_head_attention_forward','_in_projection_packed','_canonical_mask'):
        source=textwrap.dedent(inspect.getsource(getattr(F,name)))
        tree=ast.parse(source)
        # Reject alternate functional paths instead of trusting an arbitrary
        # torch version string. Numerical/device proofs remain mandatory.
        if name=='multi_head_attention_forward':
            actual=arithmetic_fingerprint(source)
            if actual!=AUDITED_ARITHMETIC:
                raise ValueError(f'Unsupported native attention arithmetic ({ARITHMETIC_ENCODING}): '
                    f'expected={AUDITED_ARITHMETIC}, actual={actual}; review source before queuing')
            branch=next((n for n in ast.walk(tree) if isinstance(n,ast.If)
                and isinstance(n.test,ast.Name) and n.test.id=='need_weights'),None)
            if branch is None:raise ValueError('Unsupported native MHA need_weights path')
            calls=[ast.unparse(n.func) for n in ast.walk(branch) if isinstance(n,ast.Call)]
            for call in ('torch.baddbmm','torch.bmm','softmax','dropout','linear'):
                if call not in calls:raise ValueError('Native attention arithmetic changed: '+call)
        result[name]=hashlib.sha256(source.encode()).hexdigest()
    result.update(torch=torch.__version__,arithmetic_encoding=ARITHMETIC_ENCODING,
        arithmetic_sha256=AUDITED_ARITHMETIC)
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
