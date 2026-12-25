"""Frozen scalar/analytic programs and compact raw arithmetic witnesses."""
from contextlib import contextmanager,nullcontext
from copy import deepcopy
import torch
from . import policy as K


def same_bits(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(
        a.detach().cpu().contiguous().reshape(-1).view(torch.uint8),b.detach().cpu().contiguous().reshape(-1).view(torch.uint8))


@contextmanager
def reduction(enabled):
    old=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=enabled
        if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is not enabled:raise ValueError('Requested reduction control unobserved')
        yield
    finally:torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=old


def trace_mode():
    from torch.utils._python_dispatch import TorchDispatchMode
    class Trace(TorchDispatchMode):
        def __init__(self):super().__init__();self.rows=[];self.phase='forward_and_internal_force_backward'
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            out=func(*args,**(kwargs or {}))
            if func in (torch.ops.aten.mm.default,torch.ops.aten.bmm.default) and all(x.dtype in (torch.float16,torch.float32) for x in args[:2]):
                if len(self.rows)>=128:raise ValueError('Bounded matrix trace exceeded')
                self.rows.append(dict(op=str(func),phase=self.phase,
                    a=args[0].detach().cpu().clone(),b=args[1].detach().cpu().clone(),out=out.detach().cpu().clone()))
            return out
    return Trace()


def role(core,case,device,scale,*,scalar,capture=False):
    xs,valid=core.FB.operands(case,device);trace=trace_mode() if capture else None
    with trace if trace else nullcontext():
        with torch.autocast(device.type,dtype=torch.float16):
            f=(core.scalar_force if scalar else core.force)(*xs[:3],valid,*xs[3:])
            y=(core.finite_program if scalar else core.two_steps)(*xs[:3],valid,*xs[3:])
        if trace:trace.phase='outer_backward'
        gs=torch.autograd.grad(core.C.weighted(y)*scale,xs)
    row=dict(force=f.detach().cpu(),output=y.detach().cpu(),scaled_gradients=[g.detach().cpu() for g in gs])
    return row,trace.rows if trace else []


def unpack(row,n,scale):
    shapes=((2,n,128),(2,n,128),(2,8,n,n),(8,16,128),(512,128),(),())
    if (set(row)!={'force','output','scaled_gradients'} or len(row['scaled_gradients'])!=7
        or any(not isinstance(row[k],torch.Tensor) or row[k].shape!=(2,n,128) or row[k].dtype!=torch.float32 for k in ('force','output'))
        or any(not isinstance(v,torch.Tensor) or v.shape!=s or v.dtype!=torch.float32 for s,v in zip(shapes,row['scaled_gradients']))):
        raise ValueError('Complete compact force/output/seven-leaf packet shapes required')
    return dict(row,gradients=[v/scale for v in row['scaled_gradients']])


def compare_roles(core,a,b,n,scale):
    a=unpack(a,n,scale);b=unpack(b,n,scale);limits=core.QUALIFICATION['scalar_force_output_outer']
    pairs=[(k,a[k],b[k]) for k in ('force','output')]+list(zip(core.NAMES,a['gradients'],b['gradients']))
    return {k:core.compare(x,y,rtol=limits['rtol'],atol=limits['atol'],norm=True) for k,x,y in pairs}


def failures(row,prefix=''):
    if isinstance(row,dict):
        if 'passed' in row:return [] if row['passed'] is True else [prefix]
        return sum((failures(v,prefix+'/'+str(k)) for k,v in row.items()),[])
    if isinstance(row,list):return sum((failures(v,prefix+'/'+str(i)) for i,v in enumerate(row)),[])
    return [prefix]


def case_checks(core,packet):
    case=tuple(packet['case']);n=case[0];scale=2.**packet['power'];roles=packet['roles']
    if (case not in K.CASES or packet['power'] not in K.POWERS or type(packet['reduction']) is not bool
        or set(roles)!={'analytic_amp','scalar_amp','cpu_scalar_amp'}):raise ValueError('Exact declared diagnostic arm/case required')
    rows={k:unpack(v,n,scale) for k,v in roles.items()};finite={}
    for name,row in rows.items():finite[name]=dict(passed=all(bool(v.isfinite().all()) for v in (row['force'],row['output'],*row['gradients'],*row['scaled_gradients'])))
    fp32=packet['first_force_fp32']
    if fp32.shape!=(2,n,128) or fp32.dtype!=torch.float32:raise ValueError('Complete FP32 first force required')
    bounds=core.QUALIFICATION['force_amp_fp32']
    force=[core.compare(a,b,rtol=bounds['rtol'],atol=bounds['atol'],norm=True) for a,b in zip(rows['analytic_amp']['force'],fp32)]
    return dict(finite=finite,amp_fp32_first_force=force,
        analytic_scalar=compare_roles(core,roles['analytic_amp'],roles['scalar_amp'],n,scale),
        cpu_replay=compare_roles(core,roles['scalar_amp'],roles['cpu_scalar_amp'],n,scale))


def old_checks(core,packet,old):
    checks={};n=packet['case'][0]
    if packet['power']!=-20 or packet['reduction'] is not True:raise ValueError('Only original settings compare to old bank')
    if old.get('case')!=packet['case']:raise ValueError('Original raw case identity changed')
    core.require_passed(core.comparisons(old),'original bank same-device checks')
    for name in ('analytic_amp','scalar_amp'):
        r=old['roles'][name]
        compact={k:r[k] for k in ('force','output','scaled_gradients')}
        checks[name]=compare_roles(core,packet['roles'][name],compact,n,core.LOSS_SCALE)
    return checks


def parity(a,b):
    return all(same_bits(a[k],b[k]) for k in ('force','output')) and all(same_bits(x,y) for x,y in zip(a['scaled_gradients'],b['scaled_gradients']))


def matrix_statistics(row):
    if (set(row)!={'op','phase','a','b','out'} or row['op'] not in ('aten.mm.default','aten.bmm.default')
        or row['phase'] not in ('forward_and_internal_force_backward','outer_backward')):
        raise ValueError('Declared matrix trace record required')
    a,b,out=row['a'],row['b'],row['out']
    if a.dtype!=b.dtype or a.dtype!=out.dtype or a.dtype not in (torch.float16,torch.float32):raise ValueError('Trace dtype changed')
    with torch.no_grad():wide=a.double()@b.double();rounded=wide.to(out.dtype)
    if out.shape!=wide.shape:raise ValueError('Trace output shape changed')
    finite=bool(wide.isfinite().all()&out.isfinite().all());tiny=torch.finfo(out.dtype).tiny
    return dict(op=row['op'],phase=row['phase'],dtype=str(out.dtype),shapes=[list(a.shape),list(b.shape)],finite=finite,
        input_subnormals=[int(((x.abs()>0)&(x.abs()<tiny)).sum()) for x in (a,b)],
        nonzero_wide_to_zero_output=int(((wide!=0)&(out==0)).sum()) if finite else None,
        differs_from_wide_rounded=int((out!=rounded).sum()) if finite else None,
        max_abs_wide_error=float((out.double()-wide).abs().max()) if finite else None)


def trace_checks(packet):
    if tuple(packet['case']) not in K.TRACE_CASES or packet['power']!=-20 or type(packet['reduction']) is not bool:raise ValueError('Fixed trace case/settings required')
    result={}
    for name in ('cpu','cuda'):
        row=packet[name]
        for role_name in ('untraced','traced'):unpack(row[role_name],packet['case'][0],2.**packet['power'])
        if not parity(row['untraced'],row['traced']):raise ValueError('Tracing changed complete values/gradients: '+name)
        matrices=row['matrices']
        if not matrices or not any(v['out'].dtype==torch.float16 and v['phase']=='outer_backward' for v in matrices):raise ValueError('Actual outer half matrix trace unobserved')
        result[name]=[matrix_statistics(v) for v in matrices]
    a,b=packet['cpu']['matrices'],packet['cuda']['matrices']
    aligned=len(a)==len(b) and all(x['op']==y['op'] and x['phase']==y['phase'] and x['a'].shape==y['a'].shape and x['b'].shape==y['b'].shape for x,y in zip(a,b))
    differences=[]
    if aligned:
        for i,(x,y) in enumerate(zip(a,b)):
            differences.append(dict(index=i,phase=x['phase'],op=x['op'],
                same_inputs=same_bits(x['a'],y['a']) and same_bits(x['b'],y['b']),same_output=same_bits(x['out'],y['out'])))
    result.update(aligned_sequence=aligned,comparisons=differences,
        first_identical_inputs_different_output=next((v for v in differences if v['same_inputs'] and not v['same_output']),None))
    return result


def collect(core,device,save,load_old,*,alive=lambda:None,progress=lambda **kwargs:None):
    before=deepcopy(core.QUALIFICATION);original=core.LOSS_SCALE;cpu={};records=[];traces=[];forward={}
    if core.cases()!=list(K.CASES) or original!=2**-20:raise ValueError('Original complete program required')
    for red,power in K.arms():
        with reduction(red):
            for index,case in enumerate(K.CASES):
                alive();scale=2.**power;key=(power,case)
                if key not in cpu:cpu[key]=role(core,case,torch.device('cpu'),scale,scalar=True)[0]
                a=role(core,case,device,scale,scalar=False)[0];s=role(core,case,device,scale,scalar=True)[0]
                # Probe scale changes backward only. Accumulation controls are
                # separately declared and need not have byte-identical forwards.
                for name,row in (('analytic',a),('scalar',s)):
                    k=(red,case,name)
                    if k not in forward:forward[k]=(row['force'].clone(),row['output'].clone())
                    elif not all(same_bits(x,row[y]) for x,y in zip(forward[k],('force','output'))):raise ValueError('Loss scale changed a forward value')
                xs,v=core.FB.operands(case,device)
                with torch.autocast(device.type,enabled=False):f=core.force(*xs[:3],v,*xs[3:]).detach().cpu()
                raw=dict(case=list(case),power=power,reduction=red,roles=dict(analytic_amp=a,scalar_amp=s,cpu_scalar_amp=cpu[key]),first_force_fp32=f)
                checks=case_checks(core,raw)
                if red and power==-20:checks['old_gpu_reproduction']=[old_checks(core,raw,load_old(rank,index)) for rank in (0,1)]
                ref=save(f'banks/r{int(red)}_p{abs(power)}_c{index:02d}.pt',raw)
                records.append(dict(case=list(case),power=power,reduction=red,raw=ref,checks=checks))
                if (index+1)%10==0:progress(stage='bank',reduction=red,power=power,cases=index+1)
    for red in K.REDUCTIONS:
        with reduction(red):
            for index,case in enumerate(K.TRACE_CASES):
                alive();raw=dict(case=list(case),power=-20,reduction=red)
                for name,d in (('cpu',torch.device('cpu')),('cuda',device)):
                    a=role(core,case,d,core.LOSS_SCALE,scalar=True)[0]
                    b,matrices=role(core,case,d,core.LOSS_SCALE,scalar=True,capture=True)
                    raw[name]=dict(untraced=a,traced=b,matrices=matrices)
                ref=save(f'traces/r{int(red)}_c{index}.pt',raw);checks=trace_checks(raw)
                traces.append(dict(case=list(case),reduction=red,raw=ref,checks=checks));progress(stage='trace',reduction=red,case=list(case))
    if core.QUALIFICATION!=before or core.LOSS_SCALE!=original:raise ValueError('Original core policy changed')
    return dict(banks=records,traces=traces)


def summary(raw):
    if set(raw)!={'banks','traces'} or len(raw['banks'])!=len(K.arms())*len(K.CASES):raise ValueError('Exact six-arm raw inventory required')
    expected=[(red,power,case) for red,power in K.arms() for case in K.CASES]
    if [(r['reduction'],r['power'],tuple(r['case'])) for r in raw['banks']]!=expected:raise ValueError('Complete ordered bank inventory required')
    if any(type(r['reduction']) is not bool or type(r['power']) is not int for r in raw['banks']):raise ValueError('Exact arm types required')
    rows=[]
    for red,power in K.arms():
        records=[r for r in raw['banks'] if r['reduction']==red and r['power']==power]
        if [tuple(r['case']) for r in records]!=list(K.CASES):raise ValueError('Complete ordered 80 cases per arm required')
        rows.append(dict(reduction=red,power=power,cases=len(records),
            failures=[dict(case=r['case'],failed=failures(r['checks'])) for r in records if failures(r['checks'])]))
    if [(v['reduction'],tuple(v['case'])) for v in raw['traces']]!=[(r,c) for r in K.REDUCTIONS for c in K.TRACE_CASES]:raise ValueError('Complete four-trace inventory required')
    return dict(arms=rows,traces=[dict(case=r['case'],reduction=r['reduction'],
        first_identical_inputs_different_output=r['checks']['first_identical_inputs_different_output']) for r in raw['traces']])
