"""Only actual event counts; no shower/causality labels or invented physics flags."""
from contextlib import contextmanager

def empty_counts():return {'jets':0}
def add_counts(a,b):
    if set(a)!= {'jets'} or set(b)!= {'jets'} or any(type(r['jets']) is not int or r['jets']<0 for r in (a,b)):
        raise ValueError('Invalid exposure count')
    return {'jets':a['jets']+b['jets']}
@contextmanager
def count_scope():yield {}
def counts_from(row,batch,**kwargs):
    if type(batch) is not int or batch<1:raise ValueError('Invalid processed batch')
    return {'jets':batch}
def supported(row):return add_counts(empty_counts(),row)['jets']>=0
