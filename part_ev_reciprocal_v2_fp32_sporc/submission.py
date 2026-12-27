from .binding import bind
bind(__name__,'submission',globals())
REQUIRED_FILES|={PACKAGE+'/'+name+'.py' for name in ('binding','controller')}
REQUIRED_FILES|={'part_ev_reciprocal_v2_fp32_source/'+name+'.py' for name in
    ('__init__','config','policy','execution','profiler','model','protocol','runtime','restart','precision',
     'verification','evidence','force_bank','controls','packets','fixtures','observations','health',
     'oracle','metrics','streams','quality','benchmark')}
REQUIRED_FILES|={'part_ev_reciprocal_v2_fp32_source/ADOPTION_20261227.md'}
