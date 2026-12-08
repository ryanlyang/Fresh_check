"""Synthetic controller records only; never GPU evidence."""
from copy import deepcopy
from part_ev_frontier_sporc.memory_policy import POLICY,arm_phases


def sample():
    return dict(device_type='cuda',allocated=2**30,reserved=2*2**30,
        peak_allocated=2**30,peak_reserved=2*2**30,inactive_split=0,allocation_retries=0,ooms=0)


def phase(name,*,cleanup=True,scope='all_ranks'):
    def edge():return dict(before=sample(),after=sample(),seconds=.01,gradients_cleared=cleanup)
    return dict(name=name,scope=scope,cleanup=cleanup,passed=True,enter=edge(),finish=sample(),leave=edge(),seconds=.1)


def attach(model,method,arm):
    model['memory_trace']=[dict(rank=i,policy=deepcopy(POLICY),initial=sample(),
        phases=[phase(n,cleanup=n!='validation') for n in arm_phases(method,arm)],final=sample()) for i in range(2)]
    model['validation']['memory_phase']=[dict(rank=i,**phase('validation')) for i in range(2)]
    for name in ('throughput','latency','full_validation'):
        model['inference'][name]['memory_phase']=phase('inference.'+name,scope='root_only')
        model['inference'][name]['memory_phase']['seconds']=model['inference'][name].get('seconds',0)+.1
    for r in model['memory_trace']:
        for p in r['phases']:
            name=p['name']
            if name in ('training','stress'):
                value=model.get(name,[{},{}])[r['rank']];p['seconds']=value.get('elapsed_seconds',0)+.1
            elif name=='validation':p['seconds']=model['validation'].get('seconds',0)+.1
            elif name=='inference':p['seconds']=sum(v['memory_phase']['seconds'] for v in model['inference'].values())+.1
            elif name=='finite_file':p['seconds']=sum(model.get('finite_file',{}).get(k,0) for k in ('processing_seconds','write_seconds','read_seconds'))+.1
