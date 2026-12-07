"""Independent CPU rake/compress scheduler and exhaustive invariant checks."""
from dataclasses import dataclass

@dataclass
class Schedule:
    root:int
    vertices:int
    edges:list
    phases:list
    unary_versions:int
    edge_versions:int
    final_root_unary:int

def make_schedule(vertices,edges,root,keys=None,*,reverse_order=False):
    if vertices==0:
        if edges or root!=-1:raise ValueError('Empty mode tree has no root or edges')
        return Schedule(-1,0,[],[],0,0,-1)
    if not 0<=root<vertices or len(edges)!=vertices-1:raise ValueError('Not a rooted tree')
    keys=list(range(vertices)) if keys is None else keys
    adj=[{} for _ in range(vertices)];stored=list(map(tuple,edges));unary=list(range(vertices))
    for eid,(a,b) in enumerate(edges):
        if a==b or not (0<=a<vertices and 0<=b<vertices) or b in adj[a]:raise ValueError('Invalid mode edge')
        adj[a][b]=eid;adj[b][a]=eid
    seen={root};pending=[root]
    while pending:
        for v in adj[pending.pop()]:
            if v not in seen:seen.add(v);pending.append(v)
    if len(seen)!=vertices:raise ValueError('Disconnected mode tree')
    active=set(range(vertices));phases=[];next_u=vertices
    ordered=lambda values:sorted(values,key=lambda v:(keys[v],v),reverse=reverse_order)
    for rnd in range(16):
        if len(active)==1:break
        leaves=ordered(v for v in active if v!=root and len(adj[v])==1)
        if leaves:
            groups={}
            for b in leaves:
                a=next(iter(adj[b]));groups.setdefault(a,[]).append(b)
            output={}
            for a in ordered(groups):output[a]=next_u;next_u+=1
            events=[]
            for b in leaves:
                a,e=next(iter(adj[b].items()))
                events.append(dict(b=b,a=a,c=-1,ub=unary[b],ua=unary[a],uo=output[a],
                    e1=e,e2=-1,enew=-1,o1=stored[e]!=(a,b),o2=False))
            for b in leaves:
                a=next(iter(adj[b]));del adj[a][b];adj[b].clear();active.remove(b)
            for a,version in output.items():unary[a]=version
            phases.append(dict(round=rnd,kind='rake',events=events))
        candidates=ordered(v for v in active if v!=root and len(adj[v])==2)
        selected=[];forbidden=set()
        for b in candidates:
            if b not in forbidden:selected.append(b);forbidden.update(adj[b])
        if selected:
            events=[]
            for b in selected:
                a,c=ordered(adj[b]);e1,e2=adj[b][a],adj[b][c];new=len(stored);stored.append((a,c))
                events.append(dict(b=b,a=a,c=c,ub=unary[b],ua=-1,uo=-1,e1=e1,e2=e2,enew=new,
                    o1=stored[e1]!=(a,b),o2=stored[e2]!=(b,c)))
            for event in events:
                b,a,c=event['b'],event['a'],event['c']
                del adj[a][b];del adj[c][b];adj[b].clear();active.remove(b)
            for event in events:
                a,c=event['a'],event['c']
                if c in adj[a]:raise ValueError('Duplicate compression shortcut')
                adj[a][c]=adj[c][a]=event['enew']
            phases.append(dict(round=rnd,kind='compress',events=events))
        if not leaves and not selected:raise ValueError('Tree contraction stalled')
    if active!={root} or next_u>2*vertices-1 or len(stored)>max(0,2*vertices-2):
        raise ValueError('Contraction exceeded declared rounds/capacity')
    result=Schedule(root,vertices,stored,phases,next_u,len(stored),unary[root]);validate_schedule(result,edges)
    return result

def validate_schedule(schedule,original):
    n=schedule.vertices
    if n==0:
        if schedule.root!=-1 or original or schedule.edges or schedule.phases or schedule.unary_versions or schedule.edge_versions or schedule.final_root_unary!=-1:raise ValueError('Malformed empty schedule')
        return True
    if (not 0<=schedule.root<n or len(original)!=n-1 or schedule.edge_versions!=len(schedule.edges)
            or not n<=schedule.unary_versions<=2*n-1 or not n-1<=schedule.edge_versions<=2*n-2
            or len(schedule.phases)>32):raise ValueError('Invalid schedule capacity')
    active=set(range(n));u=list(range(n));available_edges=set(range(len(original)))
    used_unary=set(range(n));used_edges=set(range(len(original)));last_phase=(-1,-1)
    adj=[set() for _ in range(n)]
    for a,b in original:adj[a].add(b);adj[b].add(a)
    removed=set();max_round=-1
    for phase in schedule.phases:
        order=(phase['round'],0 if phase['kind']=='rake' else 1)
        if order<=last_phase or not 0<=phase['round']<16:raise ValueError('Invalid phase ordering')
        last_phase=order
        max_round=max(max_round,phase['round']);events=phase['events'];chosen={e['b'] for e in events}
        if len(chosen)!=len(events) or schedule.root in chosen or not chosen<=active:raise ValueError('Invalid removed vertices')
        if phase['kind']=='rake':
            if chosen!={b for b in active if b!=schedule.root and len(adj[b])==1}:raise ValueError('Incomplete rake')
        elif phase['kind']=='compress':
            candidates={b for b in active if b!=schedule.root and len(adj[b])==2}
            if not chosen<=candidates or any(adj[b]&chosen for b in chosen):raise ValueError('Adjacent compressions')
            if any(not (adj[b]&chosen) for b in candidates-chosen):raise ValueError('Nonmaximal compression set')
        else:raise ValueError('Unknown contraction phase')
        for e in events:
            b,a,c=e['b'],e['a'],e['c']
            if a not in adj[b] or e['ub']!=u[b] or e['e1'] not in available_edges:raise ValueError('Invalid version/edge reference')
            if tuple(schedule.edges[e['e1']])!=((b,a) if e['o1'] else (a,b)):raise ValueError('First edge orientation')
            if c>=0:
                if (e['enew'] in used_edges or not 0<=e['enew']<schedule.edge_versions
                        or tuple(schedule.edges[e['enew']])!=(a,c)):raise ValueError('Overwritten/invalid shortcut version')
                if c not in adj[b] or e['e2'] not in available_edges or tuple(schedule.edges[e['e2']])!=((c,b) if e['o2'] else (b,c)):
                    raise ValueError('Second edge orientation')
            elif (e['ua']!=u[a] or e['uo'] in used_unary or not 0<=e['uo']<schedule.unary_versions):raise ValueError('Rake parent/output unary version')
        for e in events:
            if e['c']>=0:used_edges.add(e['enew'])
            else:used_unary.add(e['uo'])
        if phase['kind']=='rake':
            mapping={e['a']:e['uo'] for e in events}
            if len(set(mapping.values()))!=len(mapping) or any(mapping[e['a']]!=e['uo'] for e in events):raise ValueError('Aliased rake outputs')
        elif len({e['enew'] for e in events})!=len(events):raise ValueError('Aliased shortcut outputs')
        for e in events:
            b,a,c=e['b'],e['a'],e['c'];adj[a].remove(b);available_edges.remove(e['e1'])
            if c>=0:adj[c].remove(b);available_edges.remove(e['e2'])
            adj[b].clear();active.remove(b);removed.add(b)
        for e in events:
            a,c=e['a'],e['c']
            if c>=0:adj[a].add(c);adj[c].add(a);available_edges.add(e['enew'])
            else:u[a]=e['uo']
    if active!={schedule.root} or removed!=set(range(n))-{schedule.root} or available_edges or max_round>=16:
        raise ValueError('Incomplete contraction schedule')
    if u[schedule.root]!=schedule.final_root_unary:raise ValueError('Final root version differs')
    if used_unary!=set(range(schedule.unary_versions)) or used_edges!=set(range(schedule.edge_versions)):raise ValueError('Uninitialized version slots')
    return True
