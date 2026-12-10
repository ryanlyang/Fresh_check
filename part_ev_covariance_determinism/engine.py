"""Reuse the original comparison/continuation arithmetic, never traced forwards."""
import os
import torch
from part_ev_covariance_continuation.engine import Experiment as OriginalExperiment
from . import protocol as P


def apply_settings(mode):
    settings = P.MODES[mode]
    if torch.cuda.is_initialized():
        raise RuntimeError('Configure the isolated mode before CUDA initialization')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != settings['cublas_workspace']:
        raise ValueError('cuBLAS environment must be set before the new process imports torch')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = settings['cudnn_deterministic']
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(settings['deterministic_algorithms'], warn_only=False)
    check_settings(mode)
    return dict(settings)


def check_settings(mode):
    expected = P.MODES[mode]
    actual = dict(cudnn_deterministic=torch.backends.cudnn.deterministic,
                  deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
    if (actual != expected or torch.is_deterministic_algorithms_warn_only_enabled()
            or torch.backends.cudnn.benchmark or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32):
        raise ValueError('Effective execution settings differ from the reviewed mode')
    return actual


def unsupported(exc):
    return isinstance(exc, RuntimeError) and P.unsupported_message(str(exc))


class Experiment(OriginalExperiment):
    def __init__(self, *args, diagnostic_root, **kwargs):
        super().__init__(*args, **kwargs)
        self.diagnostic_root = diagnostic_root
        self.fingerprints = {}
        self.input_sequence = []

    def advance(self, count, *, traced=False):
        if traced:
            raise ValueError('Tracing is forbidden in this A/B experiment')
        if not self.R.agree(self.attempts+count <= P.POLICY['attempts_per_worker_per_rank'], self.device, self.world):
            raise ValueError('A/B worker attempt cap exceeded')
        result = super().advance(count, traced=False)
        self.input_sequence.extend({k:record[k] for k in ('attempt', 'input_sha256')} for record in result['records'])
        return result

    def save_anchor(self, saved):
        self.coordinated(lambda: P.budget(self.diagnostic_root, P.POLICY['checkpoint_budget_bytes']))
        return super().save_anchor(saved)

    def publish(self, phase, name, result):
        if phase != 'low' or result['comparison']['traced']:
            raise ValueError('No traced A/B observations')
        row = dict(phase=phase, trial=name, rank=self.rank, world_size=self.world, **result, **P.AUTHORITY)
        filename = f'{self.output.name}/low_{name}_rank_{self.rank}.json'
        self.coordinated(lambda: P.write_result(self.diagnostic_root, filename, row))
        return dict(P.reference(self.diagnostic_root, filename), trial=name)

    def compare(self, actual, reference):
        # Hash only the already-created end snapshot, never add GPU hooks/copies.
        for label, value in (('actual', actual), ('reference', reference)):
            final = value['final']
            self.fingerprints[label] = self.R.state_digest({k:final[k] for k in ('model', 'optimizer', 'scaler', 'state')})
        return super().compare(actual, reference)
