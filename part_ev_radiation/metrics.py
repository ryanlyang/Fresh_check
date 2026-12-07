"""Unchanged native working points plus explicit loss/confusion/count intervals."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta
from part_ev_fullscale.metrics import calculate_metrics

def classification_metrics(logits,labels,*,rejection=False):
    a=np.asarray(logits);y=np.asarray(labels)
    if a.shape!=(len(y),10) or not np.isfinite(a).all() or y.ndim!=1 or np.any(y<0) or np.any(y>=10):
        raise ValueError('Finite ten-class predictions and valid labels required')
    result=calculate_metrics(a,y)
    result['loss']=float((logsumexp(a.astype(np.float64),axis=1)-a[np.arange(len(y)),y]).mean())
    counts=np.bincount(10*y.astype(np.int64)+a.argmax(1),minlength=100).reshape(10,10)
    result['confusion_counts']=counts.tolist()
    result['per_class_accuracy']=(counts.diagonal()/counts.sum(1)).tolist()
    if not rejection:result.pop('qcd_rejection',None)
    else:
        for targets in result['qcd_rejection'].values():
            for row in targets.values():
                n,k=row['qcd_total'],row['qcd_accepted']
                low=float(beta.ppf(.025,k,n-k+1)) if k else 0.
                high=float(beta.ppf(.975,k+1,n-k)) if k<n else 1.
                row['qcd_acceptance_interval_95']=[low,high]
                row['rejection_interval_95']=[1/high,None if low==0 else 1/low]
        result['uncertainty_note']='Counting intervals condition on fitted signal thresholds; no training-seed or threshold uncertainty. Zero QCD survivors have no finite rejection MLE.'
    return result


