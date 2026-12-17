"""Overflow gate reconstructed from the full native continuation proof."""
def evidence(restart):
    rows=[t for t in restart['trials'] if t['trial'].startswith('overflow')]
    if len(rows)!=3 or any(t['records'][0]['skipped']!=1 for t in rows):raise ValueError('Missing real overflow trials')
    return dict(passed=True,execution='native_cuda_grad_scaler',trials=[t['trial'] for t in rows],
                origins=[t['initial_state'] for t in rows],first_skips=[t['records'][0] for t in rows])

def validate(row,restart):
    if row!=evidence(restart):raise ValueError('Overflow proof changed; full raw restart states required')
