"""CPU-only phase-memory admission. Later cache cleanup cannot erase a peak."""
import math
from part_ev_frontier_sporc.memory_policy import POLICY
from part_ev_frontier_sporc.memory_evidence import sample,phase,monotonic


def require(value,message):
    if not value:raise ValueError(message)


def finite(value):return type(value) in (int,float) and math.isfinite(value) and value>=0


def arm_phases(method,arm):
    rows=['training']+(['checkpoint_io'] if arm=='candidate' else [])+['validation','stress']
    if arm=='candidate':rows+=['pathological.'+kind+'.train' for kind in ('duplicate_geometry','mixed_multiplicity','root_alpha_low','root_alpha_high')]
    return rows+['inference']+(['finite_file'] if arm=='candidate' else [])


def validate(model,method,arm,capacity):
    traces=model.get('memory_trace')
    require(isinstance(traces,list) and [r.get('rank') for r in traces]==[0,1],'Both-rank fresh phase-memory traces required')
    for trace,peak in zip(traces,model['memory']):
        require(trace['policy']==POLICY and trace['rank']==peak['rank'],'Frozen memory lifecycle/rank identity')
        require([r['name'] for r in trace['phases']]==arm_phases(method,arm),'Complete ordered phase-memory coverage')
        samples=[sample(trace['initial'],capacity)]
        for entry in trace['phases']:
            samples.extend(phase(entry,capacity,name=entry['name'],cleanup=entry['name']!='validation'))
            if entry['name'] in ('training','stress') and entry['name'] in model:
                measured=model[entry['name']][trace['rank']]['elapsed_seconds']
                require(entry['seconds']+1e-6>=measured,'Phase duration does not cover measured training/stress')
            elif entry['name']=='validation' and 'seconds' in model['validation']:
                require(entry['seconds']+1e-6>=model['validation']['seconds'],'Validation phase does not cover end-to-end timing')
            elif entry['name']=='finite_file' and 'finite_file' in model:
                measured=sum(model['finite_file'][k] for k in ('processing_seconds','write_seconds','read_seconds'))
                require(entry['seconds']+1e-6>=measured,'Finite-file phase omits observed processing/I/O')
        samples.append(sample(trace['final'],capacity));monotonic(samples)
        require(trace['final']['peak_allocated']==peak['allocated'] and trace['final']['peak_reserved']==peak['reserved'],
            'Whole-arm reported peaks must retain every phase high water')
    records=model['validation'].get('memory_phase',[])
    require(isinstance(records,list) and [r.get('rank') for r in records]==[0,1],'Both-rank streaming validation boundary evidence')
    for r in records:
        inner=phase({k:v for k,v in r.items() if k!='rank'},capacity,name='validation')
        outer=next(p for p in traces[r['rank']]['phases'] if p['name']=='validation')
        monotonic([outer['enter']['after']]+inner+[outer['finish']])
        if 'seconds' in model['validation']:
            require(model['validation']['seconds']+1e-6>=r['seconds'],'Validation timing omits cleanup cost')
    outer=next(p for p in traces[0]['phases'] if p['name']=='inference')
    samples=[outer['enter']['after']]
    for name in ('throughput','latency','full_validation'):
        samples.extend(phase(model['inference'][name]['memory_phase'],capacity,name='inference.'+name,scope='root_only'))
        measured=model['inference'][name].get('seconds',0)
        require(model['inference'][name]['memory_phase']['seconds']+1e-6>=measured,'Inference phase omits measured work')
    require(outer['seconds']+1e-6>=sum(model['inference'][n]['memory_phase']['seconds'] for n in
        ('throughput','latency','full_validation')),'Inference parent phase omits case/cleanup cost')
    monotonic(samples+[outer['finish']])
