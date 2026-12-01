"""Deployment regressions: AST representation changes must not change math pins."""
import ast
import inspect
import pytest
from torch.nn import functional as F
from part_ev_transport import native_attention as A,protocol as P

def source():return inspect.getsource(F.multi_head_attention_forward)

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
