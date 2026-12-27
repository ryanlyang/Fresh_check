"""Synthetic core references, unchanged CE/Ranger steps, and bounded measurements."""
from copy import deepcopy
import gc
import time
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from part_ev_reciprocal_refinement_v2 import core_probe as core, verification as V
from part_ev_reciprocal_refinement import fixtures, runtime as R
from part_ev_fullscale.checkpoint import seed_everything
from part_ev_fullscale.optimizer import build_optimizer
from part_ev_screen.precision import model_precision
from . import intervention as M, policy as K
from .precision import audit_precision, validate as validate_precision


def all_passed(row):
    if isinstance(row, dict):
        return row['passed'] is True if 'passed' in row else bool(row) and all(all_passed(v) for v in row.values())
    if isinstance(row, list):
        return bool(row) and all(all_passed(v) for v in row)
    raise ValueError('Explicit nonempty comparison collections required')


def cpu(row):
    return V.cpu(row)


def weights(source):
    x = torch.zeros_like(source[0], device='cpu', requires_grad=True)
    return torch.autograd.grad(core.C.weighted(x), x)[0].detach()


class CoreOperations(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.phase = 'forward'
        self.rows = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default, torch.ops.aten.bmm.default):
            key = self.phase + ':' + str(func) + ':' + str(out.dtype)
            self.rows[key] = self.rows.get(key, 0) + 1
        return out


def validate_core_precision(row):
    allowed = {phase + ':' + op + ':torch.float32' for phase in ('forward', 'outer_backward')
               for op in ('aten.mm.default', 'aten.addmm.default', 'aten.bmm.default')}
    if not row or any(k not in allowed or type(v) is not int or v <= 0 for k, v in row.items()):
        raise ValueError('Every observed core contraction must be FP32')
    if any(not any(k.startswith(p + ':') for k in row) for p in ('forward', 'outer_backward')):
        raise ValueError('Forward and outer-backward core contractions required')


def evaluate(case, device, *, scalar, dtype=torch.float32, power=0, audit=False):
    source, valid = core.FB.operands(case, torch.device('cpu'))
    coefficients = weights(source).to(device, dtype)
    xs = tuple(v.detach().to(device, dtype).clone().requires_grad_() for v in source)
    valid = valid.to(device)
    observer = CoreOperations()
    # An outer FP16 context makes the proposed exception observable, including
    # CPU emulation. The explicit inner scope covers learned maps and forces.
    with observer, torch.autocast(device.type, dtype=torch.float16):
        with torch.autocast(device.type, enabled=False):
            args = (*xs[:3], valid, *xs[3:])
            force = (core.scalar_force if scalar else core.force)(*args)
            output = (core.finite_program if scalar else core.two_steps)(*args)
            objective = (output * coefficients).sum()
        observer.phase = 'outer_backward'
        with torch.autocast(device.type, enabled=False):
            gradients = torch.autograd.grad(objective * 2.**power, xs)
    if audit:
        validate_core_precision(observer.rows)
    return dict(force=force.detach().cpu(), output=output.detach().cpu(),
                scaled_gradients=[v.detach().cpu() for v in gradients]), observer.rows


def unscaled(row, power):
    return dict(force=row['force'], output=row['output'], gradients=[v / 2.**power for v in row['scaled_gradients']])


def comparisons(a, b):
    pairs = [('force', a['force'], b['force']), ('output', a['output'], b['output'])]
    if len(a['gradients']) != 7 or len(b['gradients']) != 7:
        raise ValueError('All seven core gradients required')
    pairs += list(zip(K.LEAVES, a['gradients'], b['gradients']))
    return {name: V.compare(x, y, **K.BOUNDS) for name, x, y in pairs}


def bank_checks(packet, fp32, fp64):
    from part_ev_reciprocal_core_precision.compute import unpack
    case = tuple(packet['case'])
    if (case not in K.CASES or type(packet['power']) is not int or packet['power'] not in K.POWERS
        or set(packet['roles']) != {'analytic_fp32', 'scalar_fp32'} or set(packet['precision']) != set(packet['roles'])):
        raise ValueError('Exact declared FP32 core packet required')
    roles = {name: unpack(row, case[0], 2.**packet['power']) for name, row in packet['roles'].items()}
    for row in packet['precision'].values():
        validate_core_precision(row)
    checks = dict(same_device=comparisons(roles['analytic_fp32'], roles['scalar_fp32']),
                  cpu_fp32={n: comparisons(v, fp32) for n, v in roles.items()},
                  cpu_fp64={n: comparisons(v, fp64) for n, v in roles.items()},
                  fp32_fp64_reference=comparisons(fp32, fp64))
    checks['first_force'] = {name: [V.compare(a, b, **K.FORCE_BOUNDS) for a, b in zip(row['force'], fp64['force'])]
                             for name, row in roles.items()}
    return checks


def bank_inventory(records):
    from part_ev_reciprocal_core_precision.compute import failures
    expected = [(case, power) for case in K.CASES for power in K.POWERS]
    if [(tuple(v['case']), v['power']) for v in records] != expected:
        raise ValueError('Every ordered original case at both fixed scales required')
    return dict(passed=all(all_passed(r['checks']) for r in records), case_count=len(K.CASES),
                packets=len(records), failed=[dict(case=r['case'], power=r['power'], failures=failures(r['checks']))
                    for r in records if not all_passed(r['checks'])])


def collect_bank(device, save, *, alive=lambda: None, progress=lambda **row: None):
    if list(K.CASES) != core.cases() or tuple(core.NAMES) != K.LEAVES:
        raise ValueError('Original full 80-case scientific inventory required')
    records = []
    for index, case in enumerate(K.CASES):
        alive()
        fp32 = unscaled(evaluate(case, torch.device('cpu'), scalar=True)[0], 0)
        fp64 = unscaled(evaluate(case, torch.device('cpu'), scalar=True, dtype=torch.float64)[0], 0)
        previous = None
        for power in K.POWERS:
            roles, audits = {}, {}
            for name, scalar in (('analytic_fp32', False), ('scalar_fp32', True)):
                roles[name], audits[name] = evaluate(case, device, scalar=scalar, power=power, audit=True)
            packet = dict(case=list(case), power=power, roles=roles, precision=audits)
            checks = bank_checks(packet, fp32, fp64)
            if previous is not None:
                checks['scale_invariance'] = {name: comparisons(unscaled(row, power), unscaled(previous[name], 0))
                                              for name, row in roles.items()}
                if any(not torch.equal(row[k], previous[name][k]) for name, row in roles.items() for k in ('force', 'output')):
                    raise ValueError('Objective scaling changed a forward value')
            else:
                previous = cpu(roles)
            ref = save(f'core/c{index:02d}_p{abs(power)}.pt', packet)
            records.append(dict(case=list(case), power=power, raw=ref, checks=checks))
        if (index + 1) % 10 == 0:
            progress(stage='core_bank', cases=index + 1, total=len(K.CASES))
    return records


def geometry_capture(vectors, geometry, binding):
    from part_ev_native_geometry.capture import capture
    from part_ev_native_geometry.policy import VERSION
    return capture(vectors, geometry, version=VERSION, binding=binding)


def geometry_check(vectors, geometry, witness, binding, execution):
    from part_ev_native_geometry.verifier import validate
    from part_ev_native_geometry.policy import VERSION
    return validate(vectors, geometry, witness, version=VERSION, binding=binding, execution=execution)


def gradient_case(n, seed, device, *, binding):
    raw = fixtures.batch(2, n, seed=seed)
    geo = V.geometry(V.values(raw, device)[2])
    run = M.qualification_role()
    roles = {role: run(raw, geo, device, role, clone_seed=seed, backward=True) for role in ('fp16', 'fp32', 'fp64')}
    return dict(n=n, seed=seed, inputs=cpu(raw), geometry=geo.cpu(), roles=roles,
                geometry_witness=geometry_capture(V.values(raw, device)[2], geo, binding))


def gradient_checks(raw):
    from part_ev_reciprocal_refinement.restart import compare
    compare(raw['inputs'], fixtures.batch(2, raw['n'], seed=raw['seed']), exact=True)
    expected = {n: p.shape for n, p in M.build_model(trim=False).named_parameters()}
    if set(raw['roles']) != {'fp16', 'fp32', 'fp64'}:
        raise ValueError('All three full-model precision roles required')
    for row in raw['roles'].values():
        if set(row['gradients']) != set(expected) or any(v.shape != expected[n] for n, v in row['gradients'].items()):
            raise ValueError('Exact original full-model gradient names/shapes required')
    return V.gradient_checks(raw['roles'])


def checkpoint_case(device):
    from part_ev_reciprocal_refinement.precision import linear_inventory
    model = original = M.build_model(trim=False, checkpointed=True)
    V.nonzero_clone(model, 618)
    model = model.to(device).train()
    other = deepcopy(model)
    for macro in other.mod.macros:
        macro.checkpointed = False
    raw = fixtures.batch(2, 65, seed=618)
    xs = V.values(raw, device)
    rng = torch.get_rng_state().clone()
    cuda = torch.cuda.get_rng_state(device) if device.type == 'cuda' else None
    roles, audits = [], []
    for target in (model, other):
        torch.set_rng_state(rng)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda, device)
        with audit_precision(target, expected_dtype=torch.float16 if device.type == 'cuda' else torch.float32) as audit:
            with model_precision(target, device, training=True):
                output = target(*xs)
                loss = torch.nn.functional.cross_entropy(output.float(), raw[1]['_label_'].to(device))
            (loss * 256).backward()
        roles.append(dict(logits=output.detach().cpu(), gradients=V.gradients(target), state=V.weights(target)))
        audits.append(audit)
    return dict(roles=roles, precision=audits, inventory=linear_inventory(original))


def checkpoint_checks(raw, *, expected_dtype):
    from part_ev_reciprocal_refinement.restart import compare
    from part_ev_reciprocal_refinement.precision import linear_inventory
    if len(raw['roles']) != 2 or len(raw['precision']) != 2:
        raise ValueError('Both checkpointed and eager witnesses required')
    if raw['inventory'] != linear_inventory(M.build_model(trim=False)):
        raise ValueError('Original complete module inventory required')
    for row, recomputed in zip(raw['precision'], (True, False)):
        validate_precision(row, expected_dtype, raw['inventory'], recomputed=recomputed)
    a, b = raw['roles']
    expected = {n: p.shape for n, p in M.build_model(trim=False).named_parameters()}
    if (set(a['gradients']) != set(expected) or a['gradients'].keys() != b['gradients'].keys()
        or any(v.shape != expected[n] for row in (a, b) for n, v in row['gradients'].items())):
        raise ValueError('Every checkpoint gradient required')
    compare(a['state'], b['state'], exact=True)
    return dict(logits=V.compare(a['logits'], b['logits'], rtol=2e-5, atol=2e-6),
                gradients={k: V.compare(v, b['gradients'][k], rtol=2e-5, atol=2e-4) for k, v in a['gradients'].items()})


def learning(device, *, binding, alive=lambda: None):
    seed_everything(101)
    model = M.build_model(trim=False).to(device)
    optimizer = build_optimizer(model, V.recipe())
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda')
    step = M.runtime_step()
    initial = V.weights(model)
    raw = fixtures.learning_batch()
    xs, labels = R.tensors(raw, device)
    history, active, first = [], set(), None
    while len(history) < K.LEARNING['maximum_attempts'] and sum(1 - r['skipped'] for r in history) < K.LEARNING['successes']:
        alive()
        row = step(model, optimizer, scaler, xs, labels, len(history), amp=device.type == 'cuda', audit=not history)
        if first is None:
            first = dict(precision=cpu(row['precision']), health=cpu(row['diagnostics']))
        active.update(n for n, p in model.named_parameters() if p.grad is not None
                      and bool(p.grad.isfinite().all()) and float(p.grad.norm()) > 0)
        history.append({k: v for k, v in row.items() if k not in ('diagnostics', 'refinement_statistics', 'precision')})
    final = V.weights(model)
    model.eval()
    same = deepcopy(initial)
    for name, value in model.named_buffers():
        same[name] = value.detach().cpu().clone()
    geo = V.geometry(xs[2])
    with torch.no_grad(), V.fixed_geometry(model, geo):
        after = model(*xs).detach().cpu()
        model.load_state_dict(same)
        before = model(*xs).detach().cpu()
    return dict(initial=initial, final=final, before_logits=before, after_logits=after,
                geometry=geo.cpu(), geometry_witness=geometry_capture(xs[2], geo, binding), inputs=cpu(raw),
                optimizer=cpu(optimizer.state_dict()), scaler=cpu(scaler.state_dict()),
                first=first, history=history, active=sorted(active))


def learning_checks(raw, *, expected_dtype):
    from part_ev_reciprocal_refinement.health import validate
    from part_ev_reciprocal_refinement.precision import linear_inventory
    from part_ev_fullscale.protocol import learning_rate
    history = raw['history']
    if not history or len(history) > K.LEARNING['maximum_attempts']:
        raise ValueError('Bounded nonempty learning history required')
    validate(raw['first']['health'])
    validate_precision(raw['first']['precision'], expected_dtype,
                       linear_inventory(M.build_model(trim=False)), recomputed=True)
    counter = 0
    for i, row in enumerate(history):
        counter += 1 - row['skipped']
        if (row['attempt'] != i + 1 or row['skipped'] not in (0, 1) or row['lookahead'] != counter % V.recipe()['lookahead_k']
            or row['learning_rate'] != learning_rate(i, V.recipe())):
            raise ValueError('Locked CE/Ranger attempt clock changed')
    labels = raw['inputs'][1]['_label_']
    from part_ev_reciprocal_refinement.restart import compare
    compare(raw['inputs'], fixtures.learning_batch(), exact=True)
    before = float(torch.nn.functional.cross_entropy(raw['before_logits'].float(), labels))
    after = float(torch.nn.functional.cross_entropy(raw['after_logits'].float(), labels))
    names = set(dict(M.build_model(trim=False).named_parameters()))
    if len(names) != 147 or set(raw['active']) - names:
        raise ValueError('Original complete gradient names required')
    optimizer = raw['optimizer']
    if (optimizer.get('schema') != 'full_ranger_v1' or len(optimizer['slow']) != 147
        or optimizer['step_counter'] != counter % V.recipe()['lookahead_k']
        or len(optimizer['inner']['state']) != 147
        or any(v['step'] != counter for v in optimizer['inner']['state'].values())):
        raise ValueError('Complete populated Ranger moments/slow weights/counter required')
    changed = {name for name in names if not torch.equal(raw['initial'][name], raw['final'][name])}
    return dict(passed=counter == K.LEARNING['successes'] and set(raw['active']) == names
                       and after <= K.LEARNING['minimum_loss_fraction'] * before
                       and R.finite_state(raw['final']) and R.finite_state(raw['optimizer']),
                attempts=len(history), successful_updates=counter, active_tensors=len(raw['active']), changed_tensors=len(changed),
                initial_loss=before, final_loss=after)


def allocator_delta(before, after):
    result = {}
    for name, key in (('allocation_retries', 'num_alloc_retries'), ('ooms', 'num_ooms')):
        a, b = before.get(key, 0), after.get(key, 0)
        if type(a) is not int or type(b) is not int or a < 0 or b < a:
            raise ValueError('Monotone per-process allocator counters required')
        result[name] = b - a
    return result


def timing_case(mode, n, device, *, alive=lambda: None):
    if mode not in K.TIMING['modes'] or n not in K.TIMING['lengths']:
        raise ValueError('Fixed full-capacity timing controls required')
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    counters_before = {k: torch.cuda.memory_stats(device).get(k, 0) for k in ('num_alloc_retries', 'num_ooms')}
    seed_everything(K.TIMING['seed'])
    factory = M.build_model if mode == 'fp32_core' else M.original.build_model
    model = factory(trim=False).to(device)
    V.nonzero_clone(model, 618)
    optimizer = build_optimizer(model, V.recipe())
    scaler = torch.amp.GradScaler('cuda')
    from part_ev_reciprocal_refinement_v2.probe_runtime import step as baseline
    step = M.runtime_step() if mode == 'fp32_core' else baseline
    b = K.TIMING['batch']
    raw = fixtures.batch(b, n, seed=2409, counts=[n] * b)
    xs, labels = R.tensors(raw, device)
    history, first_precision = [], None
    for i in range(K.TIMING['warmup']):
        alive()
        row = step(model, optimizer, scaler, xs, labels, i, amp=True, audit=i == 0)
        if i == 0:
            first_precision = cpu(row['precision'])
        history.append({k: row[k] for k in ('attempt', 'loss', 'skipped', 'scale', 'lookahead', 'gradient_norm')})
    torch.cuda.synchronize(device)
    start = time.monotonic()
    for i in range(K.TIMING['measured']):
        alive()
        row = step(model, optimizer, scaler, xs, labels, i + K.TIMING['warmup'], amp=True)
        history.append({k: row[k] for k in ('attempt', 'loss', 'skipped', 'scale', 'lookahead', 'gradient_norm')})
    torch.cuda.synchronize(device)
    seconds = time.monotonic() - start
    counters_after = {k: torch.cuda.memory_stats(device).get(k, 0) for k in counters_before}
    return dict(mode=mode, n=n, batch=b, warmup=K.TIMING['warmup'], measured=K.TIMING['measured'],
                seconds=seconds, seconds_per_attempt=seconds / K.TIMING['measured'], history=history,
                first_precision=first_precision,
                allocated=torch.cuda.max_memory_allocated(device), reserved=torch.cuda.max_memory_reserved(device),
                allocator_counters_before=counters_before, allocator_counters_after=counters_after,
                **allocator_delta(counters_before, counters_after))
