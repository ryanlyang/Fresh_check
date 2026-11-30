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
        from scipy.stats import beta,binom
        from .config import CLASSES
        for signal,targets in row['qcd_rejection'].items():
            label=CLASSES.index(signal)
            score=logits[:,label].astype(np.float64)-logits[:,0].astype(np.float64)
            ordered=np.sort(score[labels==label]);background=score[labels==0]
            for point in targets.values():
                n,k=point['qcd_total'],point['qcd_accepted']
                low=float(beta.ppf(.025,k,n-k+1)) if k else 0.
                high=float(beta.ppf(.975,k+1,n-k)) if k<n else 1.
                point['qcd_acceptance_counting_interval_95']=[low,high]
                point['rejection_counting_interval_95']=[1/high,None if low==0 else 1/low]
                if k==0:point['rejection_one_sided_lower_95']=1/(-math.expm1(math.log(.05)/n))
                # A separate order-statistic interval propagates signal-threshold
                # uncertainty through the SAME >= threshold rule. It does not
                # change the primary operating point or claim joint coverage.
                q=1-point['target_signal_efficiency'];ns=len(ordered)
                lower=int(binom.ppf(.025,ns,q));upper=int(binom.ppf(.975,ns,q))+1
                lo=None if lower==0 else float(ordered[lower-1])
                hi=None if upper>ns else float(ordered[upper-1])
                accepted_lo=len(background) if lo is None else int(np.count_nonzero(background>=lo))
                accepted_hi=0 if hi is None else int(np.count_nonzero(background>=hi))
                point['signal_threshold_order_statistic_interval_95']=[lo,hi]
                point['rejection_signal_threshold_interval_95']=[
                    None if accepted_lo==0 else n/accepted_lo,None if accepted_hi==0 else n/accepted_hi]
        row['uncertainty_note']=('Separate QCD binomial counting and signal-quantile order-statistic intervals; '
            'not a joint interval or a seed/significance claim. Threshold interval endpoints None are unbounded. '
            'Ties use the original >= convention. Model comparisons share validation events and are correlated. '
            'Zero QCD counts have no finite rejection MLE.')
    return row

