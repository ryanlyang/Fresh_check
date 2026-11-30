"""Existing ROC/tie definitions, plus all-class confusion and counting uncertainty."""
import math
import numpy as np
from scripts.run_part_ev_screen import classification_metrics as native_metrics

def classification_metrics(logits,labels,*,rejection=False):
    row=native_metrics(logits,labels,rejection=rejection)
    confusion=np.bincount(10*labels.astype(np.int64)+logits.argmax(1),minlength=100).reshape(10,10)
    row['confusion_counts']=confusion.tolist()
    row['per_class_accuracy']=(confusion.diagonal()/confusion.sum(1)).tolist()
    if rejection:
        from scipy.stats import beta
        for targets in row['qcd_rejection'].values():
            for point in targets.values():
                n,k=point['qcd_total'],point['qcd_accepted']
                low=float(beta.ppf(.025,k,n-k+1)) if k else 0.
                high=float(beta.ppf(.975,k+1,n-k)) if k<n else 1.
                point['qcd_acceptance_counting_interval_95']=[low,high]
                point['rejection_counting_interval_95']=[1/high,None if low==0 else 1/low]
                if k==0:point['rejection_one_sided_lower_95']=1/(-math.expm1(math.log(.05)/n))
        row['uncertainty_note']=('Binomial counting intervals only; fitted signal-threshold uncertainty is not included. '
            'Model comparisons share validation events and are correlated. Zero QCD counts have no finite rejection MLE.')
    return row
