"""Typed, versioned covariance *trajectory* health; never serialized restoration.

No model, optimizer or precision arithmetic changes here. Observational health
is validated in each trajectory's own measurement space, and all differences
are retained. Only the two explicitly named population ledgers are projected;
similarly named model/optimizer fields are not exceptions.
"""
from copy import deepcopy
from part_ev_covariance.observations import COUNTERS, MAXIMA, MINIMA

EXACT_HEALTH = ('events', 'low_support', 'singletons')
OBSERVATIONAL = tuple(k for k in COUNTERS if k not in EXACT_HEALTH)+MAXIMA+MINIMA
POPULATIONS = ('physical_train', 'physical_validation')
POLICY = dict(version='covariance_recomputed_health_v1', scope='sporc_real_stream_restored_continuation_only',
    world_size=2, prefix_attempts=3, continuation_attempts=3, global_batch=512, validation_checks=0,
    serialized_restoration='exact_all_fields_including_health',
    model_optimizer_bounds='unchanged_frozen_restart_PARITY',
    exact_population_fields=['jets', 'method'], exact_health_fields=list(EXACT_HEALTH),
    observational_fields=list(OBSERVATIONAL),
    observational_rule='independent_complete_source_health_validation_and_raw_difference_record',
    other_training_state='original_comparator_unchanged',
    fresh_reinitialization='separate_diagnostic_not_checkpoint_continuation_approval')


def population_pair(actual, reference):
    """Pure JSON math used by both worker and independent CPU admission."""
    from .population import validate
    if type(actual) is not dict or type(reference) is not dict:
        raise ValueError('Population records must be plain dictionaries')
    for row in (actual, reference):
        validate(row)
        if row['jets'] == 0:
            if row != dict(jets=0, method=None, health=None):
                raise ValueError('Empty covariance population must have no invented health')
        elif row['method'] != 'covariance':
            raise ValueError('Covariance continuation needs complete covariance populations')
    if any(type(actual[k]) is not type(reference[k]) or actual[k] != reference[k] for k in ('jets', 'method')):
        raise ValueError('Exact covariance population identity changed')
    differences = {}
    if actual['health'] is not None:
        for key in EXACT_HEALTH:
            if actual['health'][key] != reference['health'][key]:
                raise ValueError('Exact mask/event health counter changed: '+key)
        for key in OBSERVATIONAL:
            a, b = actual['health'][key], reference['health'][key]
            if type(a) is not type(b):
                raise ValueError('Recomputed health scalar type changed: '+key)
            if a != b:
                differences[key] = dict(actual=a, reference=b)
    return dict(actual=deepcopy(actual), reference=deepcopy(reference), differences=differences)


def _state_view(state):
    result = dict(state)
    for name in POPULATIONS:
        population = state[name]
        result[name] = dict(population, health=(None if population['health'] is None else
                           {key:population['health'][key] for key in EXACT_HEALTH}))
    return result


def compare_trajectory(actual, reference, *, original_compare, errors=None):
    """Compare full states, returning separately authenticated diagnostic evidence.

    This is intentionally a separate API. original_compare(exact=True), payload
    validation, restore and exact_loaded are not changed or routed through here.
    """
    from .config import SCHEMA
    required = {'schema', 'method', 'world_size', 'state', 'shared', 'rank_states'}
    for row in (actual, reference):
        if (type(row) is not dict or set(row) != required or row['method'] != 'covariance' or row['schema'] != SCHEMA
                or type(row['world_size']) is not int or row['world_size'] not in (1, 2)
                or type(row['state']) is not dict or type(row['shared']) is not dict
                or row['shared'].get('authority') != dict(probe='actual_sporc_root_model_v1')
                or type(row['rank_states']) is not list or len(row['rank_states']) != row['world_size']
                or row['state'] != row['shared']['state']):
            raise ValueError('Need a consistent complete covariance rank-state checkpoint')
        if any(type(row['state'].get(k)) is not int or row['state'][k] < 0 for k in ('step', 'validated_checks')):
            raise ValueError('Exact attempt/validation counters required')
    populations = {name:population_pair(actual['state'][name], reference['state'][name]) for name in POPULATIONS}
    def view(row):
        state = _state_view(row['state'])
        return dict(row, state=state, shared=dict(row['shared'], state=dict(state)))
    # Keep the existing tensor/scalar/RNG/scaler/Lookahead/cursor comparator.
    # Shallow state views do not copy, round, repair, replace or mutate tensors.
    original_compare(view(actual), view(reference), errors=errors)
    return dict(policy=deepcopy(POLICY), world_size=actual['world_size'],
        attempted_updates=actual['state']['step'], validation_checks=actual['state']['validated_checks'],
        populations=populations)


def validate_proof(proof):
    """Reconstruct the declared policy and every raw observed difference."""
    required = {'policy', 'world_size', 'attempted_updates', 'validation_checks', 'populations'}
    world_size=POLICY['world_size'];attempted_updates=POLICY['prefix_attempts']+POLICY['continuation_attempts']
    validation_checks=POLICY['validation_checks']
    if (type(proof) is not dict or set(proof) != required or proof['policy'] != POLICY
            or type(proof['world_size']) is not int or proof['world_size'] != world_size
            or type(proof['attempted_updates']) is not int or proof['attempted_updates'] != attempted_updates
            or type(proof['validation_checks']) is not int or proof['validation_checks'] != validation_checks
            or set(proof['populations']) != set(POPULATIONS)):
        raise ValueError('Covariance continuation health policy/coverage changed')
    for name, events in (('physical_train', attempted_updates*POLICY['global_batch']),
                         ('physical_validation', validation_checks*1280000)):
        row = proof['populations'][name]
        if type(row) is not dict or set(row) != {'actual', 'reference', 'differences'}:
            raise ValueError('Complete raw continuation health records required')
        reconstructed = population_pair(row['actual'], row['reference'])
        if row != reconstructed:
            raise ValueError('Health differences do not match raw observations')
        if any(value['jets'] != events for value in (row['actual'], row['reference'])):
            raise ValueError('Actual global-512 continuation/validation population changed')
    return True
