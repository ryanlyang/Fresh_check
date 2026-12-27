"""CPU-only reconstruction of actual worker retirement; no Torch import."""
import math

POLICY='relational_compiled_sporc_cooperative_retirement_v1'


def validate_shutdown(row,workers,*,cuda=True):
    if (not isinstance(row,dict) or row.get('policy')!=POLICY or row.get('started') is not True
            or row.get('main_thread') is not True or type(row.get('worker_count')) is not int or row['worker_count']!=workers
            or type(row.get('seconds')) not in (int,float) or not math.isfinite(row['seconds']) or row['seconds']<=0
            or row.get('all_workers_exhausted') is not True or row.get('private_generator_exact') is not True
            or type(row.get('drained_batches')) is not int or type(row.get('prefetch_bound')) is not int
            or row['prefetch_bound']!=2*workers or not 0<=row['drained_batches']<=row['prefetch_bound']
            or type(row.get('pin_thread_present')) is not bool or row.get('pin_thread_alive') is not False
            or cuda and row['pin_thread_present'] is not True):
        raise ValueError('Incomplete cooperative loader shutdown evidence')
    rows=row.get('workers')
    if (not isinstance(rows,list) or len(rows)!=workers or any(not isinstance(r,dict) for r in rows)
            or any(type(r.get('pid')) is not int or r['pid']<=0 or r.get('alive') is not False
                   or type(r.get('exitcode')) is not int or r['exitcode']!=0 for r in rows)
            or len({r['pid'] for r in rows})!=workers):
        raise ValueError('Incomplete clean worker exit evidence')


def validate_group(rows,rank,*,cuda=True):
    expected={'train','val'} if rank==0 else {'train'}
    if not isinstance(rows,dict) or set(rows)!=expected:raise ValueError('Incomplete rank-local loader shutdown inventory')
    for split,row in rows.items():validate_shutdown(row,1 if split=='train' else 2,cuda=cuda)
