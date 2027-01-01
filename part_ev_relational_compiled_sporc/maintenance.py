"""Read-only, submission-time maintenance caps for the existing frozen resume API."""
from datetime import datetime,timedelta,timezone
import math
import re
import shlex


def parse_time(value,local_zone=None):
    try:stamp=datetime.fromisoformat(value)
    except (TypeError,ValueError) as error:raise ValueError('Unknown maintenance timestamp: '+str(value)) from error
    if stamp.tzinfo is None:
        original=stamp
        # scontrol and this Python process use the same submit-host timezone.
        # An explicit zone exists only for deterministic local fixtures.
        if local_zone is not None:stamp=stamp.replace(tzinfo=local_zone)
        stamp=stamp.astimezone(timezone.utc)
        restored=stamp.astimezone(local_zone).replace(tzinfo=None)
        if restored!=original:raise ValueError('Nonexistent local maintenance timestamp')
    return stamp.astimezone(timezone.utc)


def a100_nodes(text):
    result=set()
    for line in text.splitlines():
        if not line.strip():continue
        fields=line.strip().split('|')
        if len(fields)!=2 or not re.fullmatch(r'[A-Za-z0-9_.-]+',fields[0]):
            raise ValueError('Unknown tier3 node/GRES inventory')
        count=sum(int(v) for v in re.findall(r'(?:^|,)gpu:a100:(\d+)(?=[(,]|$)',fields[1]))
        if count>=2:result.add(fields[0])
    if not result:raise ValueError('No same-node two-A100 resources identified in tier3')
    return result


def window(command,launch,*,buffer_hours=12,requested_hours=None,now=None,local_zone=None):
    """Calculate a shorter duration, never change jobs, saved state or gates.

    This is deliberately a duration from the submission-time clock. It does
    not promise the same absolute end after queue delay or preceding segments.
    """
    frozen=launch.get('allocation_limit_hours')
    if type(frozen) is not int or not 1<=frozen<=480:raise ValueError('Invalid frozen allocation ceiling')
    if requested_hours is None:requested_hours=frozen
    if type(requested_hours) is not int or not 1<=requested_hours<=frozen:
        raise ValueError('A maintenance cap cannot increase the frozen allocation limit')
    if type(buffer_hours) is not int or buffer_hours<1:raise ValueError('Positive maintenance buffer hours required')
    try:buffer=timedelta(hours=buffer_hours)
    except OverflowError as error:raise ValueError('Maintenance buffer is out of range') from error
    nodes=a100_nodes(command(['sinfo','-p','tier3','-N','-h','-o','%N|%G']))
    raw=command(['scontrol','show','reservation','-o'])
    reservations=[]
    for line in raw.splitlines():
        if not line.strip():continue
        fields=dict(t.split('=',1) for t in shlex.split(line) if '=' in t)
        if 'MAINT' not in fields.get('Flags','').split(','):continue
        names=fields.get('Nodes')
        if not names:raise ValueError('Maintenance reservation has no node scope')
        if names=='ALL' or 'ALL_NODES' in fields.get('Flags','').split(',') and names=='(null)':
            overlap=nodes
        elif names=='(null)':raise ValueError('Unknown maintenance node scope')
        else:
            expanded=set(command(['scontrol','show','hostnames',names]).split())
            if not expanded:raise ValueError('Cannot expand maintenance reservation nodes')
            overlap=nodes&expanded
        if not overlap:continue
        start=parse_time(fields.get('StartTime'),local_zone);end=parse_time(fields.get('EndTime'),local_zone)
        if end<=start:raise ValueError('Invalid maintenance reservation interval')
        name=fields.get('ReservationName')
        if not name:raise ValueError('Maintenance reservation has no identity')
        reservations.append((start,name,end,sorted(overlap)))
    # Read the clock after every live query/host expansion, not at startup.
    clock=datetime.now(timezone.utc) if now is None else now
    if clock.tzinfo is None or clock.utcoffset() is None:raise ValueError('Aware submission-time clock required')
    clock=clock.astimezone(timezone.utc);candidates=[]
    for start,name,end,overlap in reservations:
        if end<=clock:continue
        if start<=clock:raise ValueError('Maintenance is already active on eligible A100 nodes')
        candidates.append((start,name,end,overlap))
    if not candidates:raise ValueError('No upcoming MAINT reservation established for tier3 two-A100 nodes')
    start,name,end,overlap=min(candidates)
    cutoff=start-buffer;seconds=(cutoff-clock).total_seconds()
    hours=min(requested_hours,math.floor(seconds/3600))
    if hours<1:raise ValueError('Less than one whole hour remains before the maintenance buffer; do not submit')
    return dict(reservation=name,maintenance_start_utc=start.isoformat(),maintenance_end_utc=end.isoformat(),
        cutoff_utc=cutoff.isoformat(),calculated_at_utc=clock.isoformat(),buffer_hours=buffer_hours,
        maintenance_start_local=start.astimezone(local_zone).isoformat(),cutoff_local=cutoff.astimezone(local_zone).isoformat(),
        matching_a100_nodes=overlap,requested_ceiling_hours=requested_hours,frozen_ceiling_hours=frozen,
        resume_allocation_hours=hours,resume_allocation_minutes=hours*60,
        latest_end_if_started_now_utc=(clock+timedelta(hours=hours)).isoformat(),
        hours_available_before_cutoff=seconds/3600,rounding='down_to_whole_hours_for_frozen_resume_API',
        note='Submission-time duration cap per training allocation; queue delay and earlier chain stages reduce the buffer. '
             'No job, checkpoint or admission state changed. Frozen recovery still checks measured minimum runtime and total cost.')
