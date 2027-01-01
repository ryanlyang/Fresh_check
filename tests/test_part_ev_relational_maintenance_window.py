"""Deterministic clock/Slurm fixtures; no live reservations, jobs or data access."""
from datetime import datetime,timedelta,timezone
from copy import deepcopy
import json
import pytest
from part_ev_relational_compiled_sporc import maintenance as M,protocol as P,submission as S
from scripts import submit_part_ev_relational_compiled_sporc as CLI

UTC=timezone.utc
EST=timezone(timedelta(hours=-5))
NOW=datetime(2027,1,1,5,7,tzinfo=UTC)
LAUNCH=dict(allocation_limit_hours=480,python='/frozen/env/bin/python')


def reservation(name='jan',start='2027-01-05T08:00:00-05:00',end='2027-01-05T20:00:00-05:00',nodes='a[1-2]',flags='MAINT,ALL_NODES'):
    return f'ReservationName={name} StartTime={start} EndTime={end} Nodes={nodes} Flags={flags} State=INACTIVE'


class Commands:
    def __init__(self,rows=None,inventory=None):
        self.rows=rows or [reservation()];self.inventory=inventory or 'a1|gpu:a100:2\na2|gpu:a100:4(S:0-1)\nh1|gpu:h100:4\none|gpu:a100:1'
        self.calls=[];self.executed=[]
    def __call__(self,argv,**kwargs):
        self.calls.append(argv)
        if argv[0]=='sinfo':return self.inventory
        if argv[:3]==['scontrol','show','reservation']:return '\n'.join(self.rows)
        if argv[:3]==['scontrol','show','hostnames']:
            return {'a[1-2]':'a1\na2','h1':'h1','a1':'a1','one':'one'}.get(argv[3],'')
        self.executed.append(argv);return '{"fixture":"frozen controller invoked; no real job"}'


def test_twelve_hour_buffer_is_a_live_duration_cap_not_twelve_hour_walltime():
    calls=Commands();saved=deepcopy(LAUNCH)
    row=M.window(calls,saved,now=NOW,local_zone=EST)
    assert row['cutoff_local']=='2027-01-04T20:00:00-05:00'
    assert row['cutoff_utc']=='2027-01-05T01:00:00+00:00'
    assert row['resume_allocation_hours']==91 and row['resume_allocation_minutes']==5460
    finish=datetime.fromisoformat(row['latest_end_if_started_now_utc'])
    assert finish<=datetime.fromisoformat(row['cutoff_utc'])
    assert datetime.fromisoformat(row['maintenance_start_utc'])-finish>=timedelta(hours=12)
    assert row['matching_a100_nodes']==['a1','a2'] and saved==LAUNCH and not calls.executed


def test_preserves_a_smaller_explicit_cap_and_frozen_twenty_day_ceiling():
    assert M.window(Commands(),LAUNCH,requested_hours=24,now=NOW)['resume_allocation_hours']==24
    later=Commands([reservation('feb','2027-02-09T08:00:00-05:00','2027-02-09T20:00:00-05:00')])
    assert M.window(later,LAUNCH,now=NOW)['resume_allocation_hours']==480
    with pytest.raises(ValueError,match='increase'):M.window(Commands(),LAUNCH,requested_hours=481,now=NOW)


def test_recomputes_the_ceiling_from_the_clock_each_time():
    first=M.window(Commands(),LAUNCH,now=NOW)
    later=M.window(Commands(),LAUNCH,now=NOW+timedelta(hours=3))
    assert later['resume_allocation_hours']==first['resume_allocation_hours']-3
    assert later['cutoff_utc']==first['cutoff_utc']


def test_uses_earliest_relevant_maintenance_ignoring_other_gpus_and_ordinary_reservations():
    calls=Commands([
        reservation('ordinary','2027-01-02T08:00:00-05:00','2027-01-02T20:00:00-05:00',flags='IGNORE_JOBS'),
        reservation('h100','2027-01-02T08:00:00-05:00','2027-01-02T20:00:00-05:00',nodes='h1'),
        reservation('single','2027-01-02T08:00:00-05:00','2027-01-02T20:00:00-05:00',nodes='one'),
        reservation('later','2027-02-09T08:00:00-05:00','2027-02-09T20:00:00-05:00'),
        reservation('earlier',nodes='a1')])
    row=M.window(calls,LAUNCH,now=NOW)
    assert row['reservation']=='earlier' and row['matching_a100_nodes']==['a1']
    assert not calls.executed


@pytest.mark.parametrize('names',['ALL','(null)'])
def test_all_nodes_maintenance_scope(names):
    row=M.window(Commands([reservation(nodes=names)]),LAUNCH,now=NOW)
    assert row['resume_allocation_hours']==91


@pytest.mark.parametrize('fault',['none','active','expired','too_short','unknown_time','bad_interval','unknown_nodes','bad_gres','no_a100','naive_clock'])
def test_unknown_or_insufficient_windows_fail_before_any_submission(fault):
    calls=Commands();now=NOW
    if fault=='none':calls.rows=[reservation(flags='IGNORE_JOBS')]
    if fault=='active':calls.rows=[reservation(start='2027-01-01T00:00:00-05:00',end='2027-01-01T20:00:00-05:00')]
    if fault=='expired':calls.rows=[reservation(start='2026-12-30T08:00:00-05:00',end='2026-12-30T20:00:00-05:00')]
    if fault=='too_short':calls.rows=[reservation(start='2027-01-01T12:30:00-05:00',end='2027-01-01T20:00:00-05:00')]
    if fault=='unknown_time':calls.rows=[reservation(start='Unknown')]
    if fault=='bad_interval':calls.rows=[reservation(end='2027-01-04T20:00:00-05:00')]
    if fault=='unknown_nodes':calls.rows=[reservation(nodes='not-expandable')]
    if fault=='bad_gres':calls.inventory='bad|malformed|extra'
    if fault=='no_a100':calls.inventory='h1|gpu:h100:4'
    if fault=='naive_clock':now=NOW.replace(tzinfo=None)
    with pytest.raises(ValueError):M.window(calls,LAUNCH,now=now)
    assert not calls.executed


def test_naive_slurm_times_use_the_supplied_test_zone_and_utc_elapsed_buffer():
    calls=Commands([reservation(start='2027-01-05T08:00:00',end='2027-01-05T20:00:00')])
    row=M.window(calls,LAUNCH,now=NOW,local_zone=EST)
    assert row['cutoff_utc']=='2027-01-05T01:00:00+00:00' and row['resume_allocation_hours']==91


@pytest.mark.parametrize('value',[0,-1,True,1.5])
def test_invalid_buffer_is_not_a_submission_option(value):
    with pytest.raises(ValueError):M.window(Commands(),LAUNCH,buffer_hours=value,now=NOW)


def freeze_clock(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls,tz=None):return NOW.astimezone(tz)
    monkeypatch.setattr(M,'datetime',Clock)


def test_maintenance_preview_is_read_only_and_uses_saved_campaign(tmp_path,monkeypatch,capsys):
    assert P.source_allowed('part_ev_relational_compiled_sporc/maintenance.py')
    freeze_clock(monkeypatch);calls=Commands();saved=deepcopy(LAUNCH)
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:saved)
    monkeypatch.setattr(S,'command',calls)
    args=CLI.parse(['--mode','maintenance-plan','--output',str(tmp_path)])
    CLI.launch(args);row=json.loads(capsys.readouterr().out)
    assert row['preview_only'] is True and row['maintenance_window']['resume_allocation_hours']==91
    assert saved==LAUNCH and not calls.executed and not list(tmp_path.iterdir())


def test_resume_forwards_only_the_existing_frozen_cap_argument_and_keeps_review(tmp_path,monkeypatch,capsys):
    freeze_clock(monkeypatch);calls=Commands();saved=deepcopy(LAUNCH)
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:saved)
    monkeypatch.setattr(S,'command',calls);monkeypatch.setattr(S,'environment',lambda *a:{'fixture':'not a job'})
    args=CLI.parse(['--mode','resume','--reviewed','--output',str(tmp_path),'--maintenance-buffer-hours','12'])
    CLI.launch(args)
    command=calls.executed[0]
    assert command[1]=='-B' and command[2]==tmp_path/'source/scripts/run_part_ev_relational_compiled_sporc.py'
    assert '--phase' in command and 'resume' in command and '--reviewed' in command
    assert command[-2:]==['--resume-allocation-hours','91']
    assert '--maintenance-buffer-hours' not in command and saved==LAUNCH
    assert not list(tmp_path.iterdir())


def test_unknown_window_blocks_frozen_resume_invocation(tmp_path,monkeypatch):
    freeze_clock(monkeypatch);calls=Commands([reservation(flags='IGNORE_JOBS')])
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:LAUNCH)
    monkeypatch.setattr(S,'command',calls)
    args=CLI.parse(['--mode','resume','--reviewed','--output',str(tmp_path),'--maintenance-buffer-hours','12'])
    with pytest.raises(ValueError,match='No upcoming'):CLI.launch(args)
    assert not calls.executed


@pytest.mark.parametrize('mode',['plan','benchmark','pipeline','status','review','dispatch'])
def test_maintenance_flag_cannot_change_other_stages(tmp_path,mode):
    argv=['--mode',mode,'--output',str(tmp_path),'--maintenance-buffer-hours','12']
    if mode in ('pipeline','dispatch'):argv+=['--reviewed']
    with pytest.raises(SystemExit):CLI.parse(argv)
