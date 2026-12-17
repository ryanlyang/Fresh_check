"""Two restart generations; atomic pointer is the validation commit point."""
from copy import deepcopy
from pathlib import Path
import re
from . import protocol as P

def state_summary(state):
    """JSON-safe pointer/completion state, binding every raw health byte."""
    result=deepcopy({k:v for k,v in state.items() if k!='last_health'})
    health=state.get('last_health')
    if health is None:result['last_health']=None
    else:
        from .health import validate,identity
        validate(health)
        result['last_health']=dict(schema='reciprocal_refinement_health_ref_v1',sha256=identity(health),attempt=health['attempt'])
    return result

class CheckpointStore:
    def __init__(self,root,campaign,*,event=None):
        self.root=Path(root);self.campaign=campaign;self.event=event or (lambda _:None)
        self.pointer=self.root/'restart_index.json'

    def index(self):
        if not self.pointer.exists():return None
        row=P.checked(self.pointer)
        if row.get('schema')!='reciprocal_refinement_restart_index_v1' or row.get('campaign')!=self.campaign:
            raise ValueError('Restart pointer authority changed')
        for entry in (row['latest'],row.get('previous')):
            if entry is not None:
                if not re.fullmatch(r'restart/state_\d{8}\.pt',entry['file']):
                    raise ValueError('Invalid restart generation filename')
                P.owned(self.root,entry['file']);self.validate_references(entry['state'])
        return row

    def validate_references(self,state):
        selected=state.get('best_file')
        if selected is not None:
            if not re.fullmatch(r'selected/check_\d{2}\.pt',selected):raise ValueError('Invalid selected path')
            if P.sha(P.owned(self.root,selected))!=state['best_checkpoint_sha256']:
                raise ValueError('Referenced selected weights missing/changed')
        checks=state.get('checks',[])
        if len(checks)!=state['validated_checks']:raise ValueError('Committed check count changed')
        for i,ref in enumerate(checks,1):
            if ref['file']!=f'validation/check_{i:02d}.json':raise ValueError('Invalid validation sequence')
            if P.sha(P.owned(self.root,ref['file']))!=ref['sha256']:
                raise ValueError('Committed validation record missing/changed')

    def publish(self,payload):
        from part_ev_fullscale.checkpoint import atomic_torch_save
        old=self.index();self.validate_references(payload['state'])
        generation=1 if old is None else old['generation']+1
        relative=f'restart/state_{generation:08d}.pt';path=P.owned(self.root,relative)
        if path.exists():raise ValueError('Orphan generation must be reconciled before writing')
        self.event('before_payload');atomic_torch_save(payload,path);P.sync_directory(path.parent)
        self.event('after_payload')
        entry=dict(file=relative,sha256=P.sha(path),state=state_summary(payload['state']))
        new=P.hashed(dict(schema='reciprocal_refinement_restart_index_v1',campaign=self.campaign,
            generation=generation,latest=entry,previous=None if old is None else old['latest']))
        self.event('before_pointer');P.write(self.pointer,new);self.event('after_pointer')
        self.reclaim();self.event('after_reclaim');return entry

    def load(self):
        from part_ev_fullscale.checkpoint import trusted_load
        row=self.index()
        if row is None:return None
        entry=row['latest'];path=P.owned(self.root,entry['file'])
        if P.sha(path)!=entry['sha256']:
            raise ValueError('Latest generation corrupt; explicit audited previous fallback required')
        payload=trusted_load(path)
        if state_summary(payload['state'])!=entry['state']:raise ValueError('Restart summary/payload mismatch')
        return payload

    def reclaim(self):
        """Single producer/writer lock required, as in train/resume/probes."""
        row=self.index()
        if row is None:return
        entries=[e for e in (row['latest'],row.get('previous')) if e is not None]
        keep={e['file'] for e in entries}
        keep|={e['state']['best_file'] for e in entries if e['state'].get('best_file')}
        # Final deployment weights, if present, are separately authenticated by completion.
        keep.add('best_model_val.pt')
        committed=row['latest']['state']['validated_checks']
        for folder,pattern in (('restart',r'state_\d{8}\.pt'),('selected',r'check_\d{2}\.pt'),
                               ('validation',r'check_\d{2}\.json')):
            for path in (self.root/folder).glob('*'):
                if path.is_symlink():raise ValueError('Refuse reclaiming an output symlink')
                if not path.is_file() or not re.fullmatch(pattern,path.name):continue
                relative=path.relative_to(self.root).as_posix()
                if folder=='validation':
                    retain=int(path.stem.split('_')[-1])<=committed
                else:retain=relative in keep
                if not retain:
                    P.owned(self.root,relative).unlink();self.event('retired_'+relative)
        for folder in ('restart','selected','validation'):
            if (self.root/folder).exists():P.sync_directory(self.root/folder)
        # A hard kill bypasses atomic writers' finally blocks. Retire only
        # their exact tempfile namespace, never arbitrary .tmp/user files.
        # Authenticated index references cannot point at these names.
        formats={
            'restart':r'state_(\d{8})\.pt\.[a-z0-9_]{8}\.tmp',
            'selected':r'check_(\d{2})\.pt\.[a-z0-9_]{8}\.tmp',
            'validation':r'check_(\d{2})\.json\.[a-z0-9_]{8}\.tmp',
            '':r'(?:restart_index\.json|optimizer\.json|best_model_val\.pt|training_complete\.json)\.[a-z0-9_]{8}\.tmp'}
        for folder,pattern in formats.items():
            directory=P.owned(self.root,folder) if folder else self.root
            for path in directory.glob('*.tmp'):
                found=re.fullmatch(pattern,path.name)
                if found is None:continue
                if folder=='restart' and not 1<=int(found.group(1))<=row['generation']+1:continue
                if folder in ('selected','validation') and not 1<=int(found.group(1))<=min(50,committed+1):continue
                if path.is_symlink():raise ValueError('Owned temporary symlink forbidden')
                if not path.is_file():continue
                P.owned(self.root,path.relative_to(self.root).as_posix()).unlink()
            if directory.exists():P.sync_directory(directory)

    def select_previous(self,*,reviewed=False):
        if not reviewed:raise ValueError('Reviewed previous-generation fallback required')
        from part_ev_fullscale.checkpoint import trusted_load
        # A corrupt latest selected payload must not make a valid previous
        # generation unreachable. Authenticate the pointer, then only the
        # explicitly selected previous references; never auto-fallback.
        row=P.checked(self.pointer) if self.pointer.exists() else None
        if row is not None and (row.get('schema')!='reciprocal_refinement_restart_index_v1' or row.get('campaign')!=self.campaign):
            raise ValueError('Restart pointer authority changed')
        if row is None or row.get('previous') is None:raise ValueError('No previous generation')
        previous=row['previous'];self.validate_references(previous['state'])
        if not re.fullmatch(r'restart/state_\d{8}\.pt',previous['file']):raise ValueError('Invalid previous generation path')
        path=P.owned(self.root,previous['file'])
        if P.sha(path)!=previous['sha256']:raise ValueError('Previous generation also corrupt')
        payload=trusted_load(path)
        if state_summary(payload['state'])!=previous['state']:raise ValueError('Previous payload summary mismatch')
        audit=P.hashed(dict(schema='reciprocal_refinement_explicit_fallback_v1',campaign=self.campaign,
            from_generation=row['generation'],previous=previous,abandoned=row['latest']))
        P.write(self.root/f"fallback_{row['generation']:08d}.json",audit)
        replacement=P.hashed(dict(schema='reciprocal_refinement_restart_index_v1',campaign=self.campaign,
            generation=row['generation'],latest=previous,previous=None))
        P.write(self.pointer,replacement);self.reclaim();return payload
