"""Per-rank raw-observation witnesses never relax model/state tensor bounds."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from tests.test_part_ev_relational_template_health import observed
from part_ev_relational_template_sporc.restart import compare,health_raw
from part_ev_relational_template.health import verify_recorded_pair


def test_rank_threshold_crossings_and_every_other_tensor_remain_authenticated(observed):
    b=deepcopy(observed[3]);a=deepcopy(b);population=b['saturated']['population']
    br=np.full(population,.5,dtype=np.float64);br[:2]=[.01,.99];ar=br.copy();ar[0]=.01-1e-12
    b['saturated']=dict(count=0,population=population,examples=[])
    a['saturated']=dict(count=1,population=population,examples=[float(ar[0])])
    actual={'rank_states':[dict(last_health=a,model=torch.tensor([1.])),dict(last_health=b,model=torch.tensor([1.]))]}
    expected={'rank_states':[dict(last_health=b,model=torch.tensor([1.])),dict(last_health=b,model=torch.tensor([1.]))]}
    errors={}
    with health_raw([{'saturated':ar},{'saturated':br}],[{'saturated':br},{'saturated':br}]):compare(actual,expected,errors=errors)
    assert verify_recorded_pair(a,b,errors)[0]['crossings']
    with pytest.raises(ValueError,match='Missing threshold'):compare(actual,expected)
    bad=deepcopy(actual);bad['rank_states'][1]['model']+=.01
    with health_raw([{'saturated':ar},{'saturated':br}],[{'saturated':br},{'saturated':br}]),pytest.raises(ValueError,match='bound'):
        compare(bad,expected)
    with pytest.raises(ValueError):compare(actual,expected,exact=True)
