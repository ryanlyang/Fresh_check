"""Deployment regressions: AST representation changes must not change math pins."""
import ast
import copy
import hashlib
import inspect
import pytest
import torch
from torch.nn import functional as F
from part_ev_transport import native_attention as A,protocol as P

def source():return inspect.getsource(F.multi_head_attention_forward)

# Captured from the user's Tigris diagnostic: Python 3.10.20, Torch 2.13.0+cu126.
# The original normalized digest was 1e05ed2cafcf648a11a7f1b2120f5b460fbc96b629b1e38319a0930bfe78bcba.
# A separate fixture (not transformed from the locally installed Torch) retains
# the entire reported branch; only its wrapper is synthetic.
TIGRIS_213_SOURCE='''def reported_native_attention():
    if need_weights:
        (_B, _Nt, E) = q.shape
        q_scaled = q * math.sqrt(1.0 / float(E))
        if is_causal and attn_mask is None:
            raise AssertionError('FIXME: is_causal not implemented for need_weights')
        if attn_mask is not None:
            attn_output_weights = torch.baddbmm(attn_mask, q_scaled, k.transpose(-2, -1))
        else:
            attn_output_weights = torch.bmm(q_scaled, k.transpose(-2, -1))
        if not torch.jit.is_scripting():
            del q_scaled, k
        attn_output_weights = softmax(attn_output_weights, dim=-1)
        if dropout_p > 0.0:
            attn_output_weights = dropout(attn_output_weights, p=dropout_p)
        attn_output = torch.bmm(attn_output_weights, v)
        if not torch.jit.is_scripting():
            del v
        attn_output = attn_output.transpose(0, 1).reshape(tgt_len * bsz, embed_dim)
        attn_output = linear(attn_output, out_proj_weight, out_proj_bias)
        attn_output = attn_output.view(tgt_len, bsz, attn_output.size(1))
        attn_output_weights = attn_output_weights.view(bsz, num_heads, tgt_len, src_len)
        if average_attn_weights:
            attn_output_weights = attn_output_weights.mean(dim=1)
        if not is_batched:
            attn_output = attn_output.squeeze(1)
            attn_output_weights = attn_output_weights.squeeze(0)
        return (attn_output, attn_output_weights)
'''


def test_reported_tigris_213_branch_shares_audited_digest_and_pins_actual_source(monkeypatch):
    assert A.arithmetic_fingerprint(TIGRIS_213_SOURCE)==A.AUDITED_ARITHMETIC
    actual=inspect.getsource
    monkeypatch.setattr(A.inspect,'getsource',lambda fn:
        TIGRIS_213_SOURCE if fn is F.multi_head_attention_forward else actual(fn))
    identity=A.source_identity()
    assert identity['multi_head_attention_forward']==hashlib.sha256(TIGRIS_213_SOURCE.encode()).hexdigest()
    assert identity['arithmetic_sha256']==A.AUDITED_ARITHMETIC


@pytest.mark.parametrize('before,after',[
    ('transpose(0, 1).reshape','transpose(1, 0).reshape'),
    ('transpose(0, 1).reshape','transpose(0, 2).reshape'),
    ('reshape(tgt_len * bsz, embed_dim)','reshape(bsz * tgt_len, embed_dim)'),
    ('reshape(tgt_len * bsz, embed_dim)','reshape(tgt_len, bsz * embed_dim)'),
    ('transpose(0, 1).reshape','transpose(0, 1).view'),
    ('transpose(0, 1).reshape','transpose(0, 1).flip(0).reshape'),
    ('attn_output = attn_output.transpose','other_output = attn_output.transpose'),
    ('q_scaled = q *','q_scaled = q /'),
    ('dim=-1','dim=0'),
    ('p=dropout_p','p=0.0'),
    ('out_proj_weight, out_proj_bias','out_proj_weight, None'),
])
def test_213_normalization_rejects_unaudited_output_layout_or_arithmetic(before,after):
    assert before in TIGRIS_213_SOURCE
    assert A.arithmetic_fingerprint(TIGRIS_213_SOURCE.replace(before,after))!=A.AUDITED_ARITHMETIC


@pytest.mark.parametrize('batch,particles',[(1,1),(1,7),(2,1),(2,7),(2,128)])
@pytest.mark.parametrize('dtype',[torch.float64,torch.float32,torch.float16])
def test_213_reshape_output_matches_deployed_contiguous_fold_and_all_gradients(batch,particles,dtype):
    rng=torch.Generator().manual_seed(213)
    mha=torch.nn.MultiheadAttention(128,8,dtype=dtype)
    other=copy.deepcopy(mha)
    weights=torch.randn(batch,8,particles,particles,dtype=dtype,generator=rng,requires_grad=True)
    values=torch.randn(batch*8,particles,16,dtype=dtype,generator=rng,requires_grad=True)
    weights_213=weights.detach().clone().requires_grad_()
    values_213=values.detach().clone().requires_grad_()
    actual=A.ordinary(weights,values,mha)
    product=torch.bmm(weights_213.view(batch*8,particles,particles),values_213)
    expected=F.linear(product.transpose(0,1).reshape(particles*batch,128),
        other.out_proj.weight,other.out_proj.bias).view(particles,batch,128)
    assert torch.equal(actual,expected)
    probe=torch.randn(actual.shape,dtype=dtype,generator=rng)
    actual_grad=torch.autograd.grad(actual,(weights,values,mha.out_proj.weight,mha.out_proj.bias),probe)
    expected_grad=torch.autograd.grad(expected,(weights_213,values_213,other.out_proj.weight,other.out_proj.bias),probe)
    assert all(torch.isfinite(g).all() for g in (*actual_grad,*expected_grad))
    assert all(torch.equal(a,b) for a,b in zip(actual_grad,expected_grad))


def old_torch_variant(text):
    """Audited v2.5.1 versus v2.12 differences: names, guard style, deletions.

    Compared against the official v2.5.1 functional.py need_weights branch,
    lines 5791..5822. No arithmetic expression is replaced or omitted here.
    """
    class OldStyle(ast.NodeTransformer):
        def visit_Name(self,node):
            node.id={'_B':'B','_Nt':'Nt'}.get(node.id,node.id);return node
        def visit_If(self,node):
            condition=ast.unparse(node.test)
            if condition=='not torch.jit.is_scripting()' and all(isinstance(s,ast.Delete) for s in node.body):return None
            if condition=='is_causal and attn_mask is None':
                return ast.Assert(test=ast.UnaryOp(op=ast.Not(),operand=node.test),msg=ast.Constant(value='causal guard'))
            return self.generic_visit(node)
    return ast.unparse(ast.fix_missing_locations(OldStyle().visit(ast.parse(text))))

def test_old_and_new_audited_torch_branches_share_structural_digest():
    current=source();old=old_torch_variant(current)
    assert A.arithmetic_fingerprint(current)==A.arithmetic_fingerprint(old)==A.AUDITED_ARITHMETIC
    assert A.source_identity()['arithmetic_encoding']==A.ARITHMETIC_ENCODING
    assert A.source_identity()['arithmetic_sha256']==A.AUDITED_ARITHMETIC

def test_missing_native_branch_fails_clearly():
    with pytest.raises(ValueError,match='need_weights path'):
        A.arithmetic_fingerprint('def unsupported():\n    return None\n')

def test_fingerprint_never_depends_on_ast_dump_show_empty_defaults(monkeypatch):
    text=source();expected=A.arithmetic_fingerprint(text)
    real=ast.dump
    if 'show_empty' in inspect.signature(ast.dump).parameters:
        assert real(ast.parse('x=f()'))!=real(ast.parse('x=f()'),show_empty=True)
    else:
        assert 'keywords=[]' in real(ast.parse('x=f()'))  # Python 3.10 representation.
    monkeypatch.setattr(ast,'dump',lambda *a,**k:(_ for _ in ()).throw(AssertionError('version-dependent ast.dump used')))
    assert A.arithmetic_fingerprint(text)==expected
    # Construct the same syntax using the old grammar feature set.
    real_parse=ast.parse
    monkeypatch.setattr(ast,'parse',lambda text,*a,**k:real_parse(text,*a,**dict(k,feature_version=(3,10))))
    assert A.arithmetic_fingerprint(text)==expected

@pytest.mark.parametrize('before,after',[
    ('q_scaled = q *','q_scaled = q /'),
    ('dim=-1','dim=0'),
    ('p=dropout_p','p=0.0'),
    ('out_proj_weight, out_proj_bias','out_proj_weight, None'),
])
def test_meaningful_arithmetic_changes_still_fail(before,after):
    text=source();assert before in text
    assert A.arithmetic_fingerprint(text.replace(before,after))!=A.AUDITED_ARITHMETIC

def test_math_cannot_hide_inside_an_ignored_jit_or_causal_guard():
    for condition in ('not torch.jit.is_scripting()','is_causal and attn_mask is None'):
        tree=ast.parse(source())
        branch=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='need_weights')
        branch.body.insert(0,ast.If(test=ast.parse(condition,mode='eval').body,
            body=[ast.Assign(targets=[ast.Name(id='q_scaled',ctx=ast.Store())],
                value=ast.BinOp(left=ast.Name(id='q_scaled',ctx=ast.Load()),op=ast.Div(),right=ast.Constant(value=2)))],orelse=[]))
        assert A.arithmetic_fingerprint(ast.unparse(ast.fix_missing_locations(tree)))!=A.AUDITED_ARITHMETIC

def test_prepare_compatibility_failure_precedes_any_dataset_scan(tmp_path,monkeypatch):
    from part_ev_transport import native_attention
    env={'torch_cuda':'fixture'}
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:dict(environment=env,data='must_not_read'))
    monkeypatch.setattr(P,'check_storage',lambda *a,**k:None)
    monkeypatch.setattr(P,'runtime_environment',lambda:env)
    monkeypatch.setattr(native_attention,'source_identity',lambda:(_ for _ in ()).throw(ValueError('compatibility fixture')))
    monkeypatch.setattr('part_ev_fullscale.data.inspect_dataset',lambda *a,**k:pytest.fail('dataset scanned before compatibility'))
    monkeypatch.setattr('part_ev_message_study.controls.verify_data_contents',lambda *a,**k:pytest.fail('dataset hashed before compatibility'))
    with pytest.raises(ValueError,match='compatibility fixture'):P.prepare(tmp_path)

def test_worker_inspect_checks_compatibility_without_submitting_or_scanning(monkeypatch,capsys):
    from scripts import run_part_ev_transport as worker
    from types import SimpleNamespace
    called=[]
    monkeypatch.setattr(worker.platform,'system',lambda:'Linux')
    monkeypatch.setattr(worker.platform,'machine',lambda:'aarch64')
    monkeypatch.setattr(A,'source_identity',lambda:called.append('guard') or {})
    monkeypatch.setattr(P,'runtime_environment',lambda:called.append('environment') or {})
    assert worker.main(SimpleNamespace(phase='inspect',platform='tigris'))==0
    assert called==['guard','environment'] and capsys.readouterr().out.strip()=='{}'
