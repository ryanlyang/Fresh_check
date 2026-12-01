"""Typed native-path identity checks, used only by disposable admission probes.

Only preparation and disposable probes call the tensor checks; production
training and restart arithmetic are untouched. Torch is imported lazily so
launcher/config/evidence inspection stays CPU-light.
"""
import math


def identity_policy(parity):
    return dict(version='post_forward_batchnorm_fp32_v1',
                scope='registered_batchnorm_running_mean_and_var_only',
                rtol=parity['forward_rtol'], atol=parity['forward_atol'],
                amp_stats='same_fp32_bounds', initial_state='exact',
                copied_state='exact', other_post_forward_state='exact')


def state_inventory(model, keys=None):
    """Discover exceptions by registered module type/ownership, never suffix.

    BatchNorm and SyncBatchNorm deliberately have the same canonical inventory:
    preparation runs on CPU before the worker's SyncBatchNorm conversion.
    """
    import torch
    from torch.nn.modules.batchnorm import _BatchNorm
    state = model.state_dict()
    keys = set(state) if keys is None else set(keys)
    if not keys <= set(state):
        raise ValueError('Identity inventory: missing shared state')
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    stats = {}
    for name, module in model.named_modules():
        if not isinstance(module, _BatchNorm):
            continue
        for buffer in ('running_mean', 'running_var'):
            key = name + '.' + buffer if name else buffer
            tensor = module._buffers.get(buffer)
            if tensor is not None and key in keys:
                if (tensor.dtype != torch.float32 or key in parameters
                        or buffers.get(key) is not tensor):
                    raise ValueError('Identity inventory: unsupported BatchNorm buffer ' + key)
                stats[key] = dict(module=name, buffer=buffer)
    tensors = {}
    for key in sorted(keys):
        tensor = state[key]
        if key not in parameters and key not in buffers:
            raise ValueError('Identity inventory: unregistered tensor ' + key)
        tensors[key] = dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
                            role='parameter' if key in parameters else 'buffer')
    return dict(tensors=tensors, batchnorm_running_stats=dict(sorted(stats.items())))


def _tensor_pair(actual, expected, key, metadata):
    import torch
    if (not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor)
            or list(actual.shape) != metadata['shape'] or actual.shape != expected.shape
            or str(actual.dtype) != metadata['dtype'] or actual.dtype != expected.dtype
            or actual.device != expected.device):
        raise ValueError('Identity state shape/dtype/device changed: ' + key)
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError('Nonfinite identity state: ' + key)


def exact_state(actual, expected, inventory):
    """Initialization and immediate copy/restore must include exact BN stats."""
    import torch
    if set(actual) != set(expected) or set(actual) != set(inventory['tensors']):
        raise ValueError('Identity state key coverage changed')
    for key, metadata in inventory['tensors'].items():
        _tensor_pair(actual[key], expected[key], key, metadata)
        if not torch.equal(actual[key], expected[key]):
            raise ValueError('Exact identity state changed: ' + key)


def post_forward_state(actual, expected, inventory, policy):
    """Bound only FP32 BN running statistics after equivalent forward/backward.

    Statistics use the original FP32 forward bounds even in the AMP probe.
    Ratios are computed in FP64 from the stored FP32 values, not from rounded
    FP32 subtractions. No tensor is modified or restored by this check.
    """
    import torch
    if set(actual) != set(expected) or set(actual) != set(inventory['tensors']):
        raise ValueError('Identity state key coverage changed')
    stats = inventory['batchnorm_running_stats']
    errors = {}
    exact_keys = []
    for key, metadata in inventory['tensors'].items():
        a, b = actual[key], expected[key]
        _tensor_pair(a, b, key, metadata)
        if key not in stats:
            if not torch.equal(a, b):
                raise ValueError('Exact post-forward identity state changed: ' + key)
            exact_keys.append(key)
            continue
        if metadata['dtype'] != 'torch.float32' or metadata['role'] != 'buffer':
            raise ValueError('Only registered FP32 BatchNorm statistics may be bounded')
        error = (a.double() - b.double()).abs()
        ratio = error / (policy['atol'] + policy['rtol'] * b.double().abs())
        maximum = float(error.max()) if error.numel() else 0.
        normalized = float(ratio.max()) if ratio.numel() else 0.
        if not math.isfinite(normalized) or normalized > 1:
            raise ValueError('BatchNorm post-forward identity bound exceeded: ' + key)
        errors[key] = dict(max_abs_error=maximum, max_tolerance_ratio=normalized,
                           exact=torch.equal(a, b))
    return dict(policy=dict(policy), inventory=inventory, exact_keys=sorted(exact_keys),
                batchnorm_errors=errors)


def validate_post_forward_state(row, inventory, policy):
    """Recheck coverage/type/error evidence against the prepared inventory."""
    def require(value):
        if not value:
            raise ValueError('Post-forward identity evidence changed or incomplete')
    require(set(row) == {'policy', 'inventory', 'exact_keys', 'batchnorm_errors'})
    require(row['policy'] == policy and row['inventory'] == inventory)
    stats = inventory['batchnorm_running_stats']
    require(row['exact_keys'] == sorted(set(inventory['tensors']) - set(stats)))
    require(set(row['batchnorm_errors']) == set(stats))
    for key, owner in stats.items():
        require(owner['buffer'] in ('running_mean', 'running_var'))
        require(key == (owner['module'] + '.' if owner['module'] else '') + owner['buffer'])
        require(inventory['tensors'][key]['dtype'] == 'torch.float32'
                and inventory['tensors'][key]['role'] == 'buffer')
        error = row['batchnorm_errors'][key]
        require(set(error) == {'max_abs_error', 'max_tolerance_ratio', 'exact'})
        require(all(type(error[k]) in (int, float) and math.isfinite(error[k]) and error[k] >= 0
                    for k in ('max_abs_error', 'max_tolerance_ratio')))
        require(error['max_tolerance_ratio'] <= 1 and type(error['exact']) is bool)
        require(error['exact'] == (error['max_abs_error'] == 0)
                and (error['max_abs_error'] == 0) == (error['max_tolerance_ratio'] == 0))
