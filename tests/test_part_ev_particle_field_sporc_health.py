"""Per-rank observation policy; labelled logic envelopes are not GPU proof."""
from copy import deepcopy
import pytest
import torch
from tests.test_part_ev_particle_field_health import observed,crossing_fixture
from part_ev_particle_field_sporc.restart import compare,health_raw
from part_ev_particle_field.health import verify_recorded_pair

def test_rank_threshold_crossings_preserve_raw_witnesses_and_all_tensor_bounds(observed):
    a,b,ar,br=crossing_fixture(observed)
    actual={'rank_states':[dict(last_health=a,model=torch.tensor([1.])),dict(last_health=b,model=torch.tensor([1.]))]}
    expected={'rank_states':[dict(last_health=b,model=torch.tensor([1.])),dict(last_health=b,model=torch.tensor([1.]))]}
    errors={}
    with health_raw([ar,br],[br,br]):compare(actual,expected,errors=errors)
    assert verify_recorded_pair(a,b,errors)[0]['crossings']
    with pytest.raises(ValueError,match='Missing raw'):compare(actual,expected)
    bad=deepcopy(actual);bad['rank_states'][1]['model']+=.01
    with health_raw([ar,br],[br,br]),pytest.raises(ValueError,match='bound'):compare(bad,expected)
    with pytest.raises(ValueError):compare(actual,expected,exact=True)
