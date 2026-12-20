"""Bounded Linux process-tree/cgroup memory and tiny active profiles."""
import os
import threading
import time
from pathlib import Path
import torch


class HostSampler:
    """Continuous process-tree samples plus kernel HWM/cgroup peak records."""
    def __init__(self):
        self.event=threading.Event();self.samples=0;self.peak=0;self.thread=None;self.error=None
    def start(self):
        def collect():
            try:
                while not self.event.is_set():
                    row=memory();self.peak=max(self.peak,row['process_tree_rss']);self.samples+=1
                    self.event.wait(.02)
            except BaseException as error:self.error=error
        self.thread=threading.Thread(target=collect,daemon=True);self.thread.start();return self
    def stop(self):
        self.event.set()
        if self.thread is not None:self.thread.join(timeout=10)
        if self.thread is not None and self.thread.is_alive():raise RuntimeError('Host sampler did not stop')
        if self.error is not None:raise RuntimeError('Host sampler failed') from self.error
        return dict(memory(),sampled_process_tree_peak=self.peak,samples=self.samples)

def memory():
    # Persistent validation workers can be children of root_call's helper
    # thread. Enumerate children of every task, as in the qualified SPORC path.
    from part_ev_frontier_sporc.diagnostics import memory as whole_tree
    return whole_tree()

def process_peak(row):
    if type(row.get('process_tree_hwm_sum')) is not int or row['process_tree_hwm_sum']<=0:raise ValueError('Observed host high water required')
    return max(row['process_tree_hwm_sum'],row['process_tree_rss'],row.get('sampled_process_tree_peak',0))
