"""Slow, independently expressed direct-arithmetic finite program for tiny probes.

No production geometry/axis/antenna helpers are imported. Python loops and
detached scalar ranking are intentional here, never used by production.
"""
import math
import torch
from .config import SCIENCE as C

PAIRS=((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))


def angle(v):return torch.atan2(v.sin(),v.cos())


def coord(p):
    norm=torch.sqrt(sum(p[i]*p[i] for i in range(3)))
    energy=torch.maximum(p[3],norm);proxy=torch.stack((p[0],p[1],p[2],energy))
    pt=torch.sqrt(p[0]*p[0]+p[1]*p[1])
    if float(pt.detach())<1e-9:return proxy,pt,pt*0,pt*0,pt*0
    mass2=(energy-norm)*(energy+norm)
    y=torch.asinh(p[2]/torch.sqrt(pt*pt+mass2));phi=torch.atan2(p[1],p[0])
    return proxy,pt,y,phi,mass2


def d2(left,right):return (left[2]-right[2])**2+angle(left[3]-right[3])**2


def dot(left,right):
    # Direct cylinder expression, deliberately independent of stable production form.
    return torch.cosh(left[2]-right[2])-torch.cos(left[3]-right[3])


def squash(value):
    a=torch.log1p(value)
    return a/(1+a)


def single(x,v,valid,*,alternative=False):
    zero=x.new_zeros(());zvec=x.new_zeros(4);nrows=len(x)
    zero_feature=x.new_zeros(32)
    entries=[coord(v[i]) if bool(valid[i]) else (zvec,zero,zero,zero,zero) for i in range(nrows)]
    ids=[i for i in range(nrows) if bool(valid[i]) and float(entries[i][1].detach())>=1e-9]
    n=len(ids);total=sum((entries[i][1] for i in ids),zero)
    jet=coord(sum((entries[i][0] for i in ids),zvec))
    live_jet=n>=3 and float(jet[1].detach())>=1e-9
    keys={i:tuple(float(a.detach()) for a in (
        entries[i][2]-jet[2],angle(entries[i][3]-jet[3]),entries[i][1],entries[i][4],
        entries[i][0][0]*jet[3].cos()+entries[i][0][1]*jet[3].sin(),
        -entries[i][0][0]*jet[3].sin()+entries[i][0][1]*jet[3].cos(),entries[i][0][2],entries[i][0][3]))
        for i in ids}
    anchors=[];anchor_ids=[];nearest={i:None for i in ids};ties=[];margins=[]
    for k in range(4):
        scores={}
        for i in ids:
            d=nearest[i]
            if k==0:scores[i]=float(entries[i][1].detach())
            elif d is not None and d>0:scores[i]=float(entries[i][1].detach())*d/(d+.1**2)
        top=max(scores.values(),default=0.)
        choices=[i for i,s in scores.items() if s==top and s>0]
        ordered=sorted(scores.values(),reverse=True)
        ties.append(len(choices));margins.append(top-(ordered[1] if len(ordered)>1 else 0.))
        if not choices:
            anchors.append(zvec);anchor_ids.append([]);continue
        key=min(keys[i] for i in choices);same=[i for i in choices if keys[i]==key]
        p=sum((entries[i][0] for i in same),zvec)/len(same)
        anchors.append(p);anchor_ids.append(same);a=coord(p)
        for i in ids:
            dd=float(d2(entries[i],a).detach())
            nearest[i]=dd if nearest[i] is None else min(nearest[i],dd)
    active=[a for a in range(4) if anchor_ids[a]]
    hard={i:(entries[i][1]/total)/(entries[i][1]/total+.02) for i in ids}
    axes=list(anchors)
    def assign(axes,means):
        output=[[zero for _ in range(4)] for _ in range(nrows)]
        for i in ids:
            if not active:continue
            logs=[]
            for a in active:
                score=-d2(entries[i],coord(axes[a]))/(2*.12**2)
                if means is not None:score=score+2*torch.tanh((x[i]*means[a]).sum()/math.sqrt(32))
                logs.append(score)
            weights=torch.softmax(torch.stack(logs),0)
            for j,a in enumerate(active):output[i][a]=weights[j]
        return output
    def context(m):
        result=[]
        for a in range(4):
            den=sum((m[i][a]*hard[i]*entries[i][1] for i in ids),zero)
            if float(den.detach())>0:
                result.append(sum((m[i][a]*hard[i]*entries[i][1]*x[i] for i in ids),zero_feature)/den)
            else:result.append(zero_feature)
        return result
    m=assign(axes,None);means=context(m);bad=False
    for _ in range(3):
        m=assign(axes,means)
        axes=[.25*anchors[a]+.75*sum((m[i][a]*hard[i]*entries[i][0] for i in ids),zvec)
              if a in active else zvec for a in range(4)]
        means=context(m)
        if any(float(coord(axes[a])[1].detach())<1e-9 for a in active):bad=True
    live_jet=live_jet and len(active)>=2 and not bad
    xi=[[zero for _ in range(4)] for _ in range(nrows)]
    support=[];eff=[]
    for a in range(4):
        for i in ids:
            tau=1/len(anchor_ids[a]) if i in anchor_ids[a] else 0.
            xi[i][a]=.25*tau+.75*m[i][a]*hard[i]
        h=sum((xi[i][a]*entries[i][1] for i in ids),zero);support.append(h)
        den=sum(((xi[i][a]*entries[i][1])**2 for i in ids),zero)
        eff.append(h*h/den if float(den.detach())>0 else zero)
    features=[];gates=[];masses=[]
    for a,b in PAIRS:
        if a not in active or b not in active:
            features.append(x.new_zeros(356));gates.append(zero);masses.append(torch.stack((zero,zero)));continue
        ca,cb=coord(axes[a]),coord(axes[b]);fa=support[a]/total;fb=support[b]/total
        hard_scale=2*support[a]*support[b]/(support[a]+support[b])
        overlap=sum((entries[i][1]*m[i][a]*m[i][b] for i in ids),zero)/torch.sqrt(
            sum((entries[i][1]*m[i][a]**2 for i in ids),zero)*sum((entries[i][1]*m[i][b]**2 for i in ids),zero))
        overlap=overlap.clamp(0,1);sep=d2(ca,cb);opening=dot(ca,cb)
        soft={i:1/(1+(entries[i][1]/(.1*hard_scale))**2) for i in ids}
        bases=[[soft[i]*entries[i][1]/total for i in ids],[soft[i]/n for i in ids]]
        mass=[sum(u,zero) for u in bases]
        neff=[mass[j]**2/sum((value*value for value in bases[j]),zero) for j in range(2)]
        gate=fa/(fa+.02)*fb/(fb+.02)*sep/(sep+.05**2)*(1-overlap)*mass[1]/(mass[1]+.02)
        if not live_jet:gate=gate*0
        blocks=[]
        for u in bases:
            for delta in (.02,.08):
                epsilon=delta**2/2
                da=[dot(ca,entries[i])+epsilon for i in ids];db=[dot(cb,entries[i])+epsilon for i in ids]
                independent=[1/aa+1/bb for aa,bb in zip(da,db)]
                shape=[1/(aa*bb) if not alternative else 1/(aa+epsilon)+1/(bb+epsilon)
                       for aa,bb in zip(da,db)]
                ratios=[opening/(aa+bb) if not alternative else sh/ii
                        for aa,bb,sh,ii in zip(da,db,shape,independent)]
                wa=[ui*aa for ui,aa in zip(u,shape)];wi=[ui*ii for ui,ii in zip(u,independent)]
                pa=[value/sum(wa,zero) for value in wa];pi=[value/sum(wi,zero) for value in wi]
                rel=sum((ii*rr for ii,rr in zip(pi,ratios)),zero)
                mu=sum((w*x[i] for w,i in zip(pi,ids)),zero_feature)
                contrast=sum(((wa-wi)*x[i] for wa,wi,i in zip(pa,pi,ids)),zero_feature)
                br=[squash(r) for r in ratios];p0=[uu/sum(u,zero) for uu in u]
                js=sum((.5*(aa*torch.log(aa/((aa+ii)/2))+ii*torch.log(ii/((aa+ii)/2)))
                        for aa,ii in zip(pa,pi)),zero).clamp(0,math.log(2))
                scalars=torch.stack((squash(rel),sum((w*r for w,r in zip(p0,br)),zero),
                    sum((w*r*r for w,r in zip(p0,br)),zero),js,
                    1/(n*sum((w*w for w in pa),zero)),1/(n*sum((w*w for w in pi),zero))))
                blocks.append(torch.cat((mu,contrast,scalars)))
        meta=torch.stack((fa+fb,(fa-fb)**2,sep/(sep+.8**2),overlap,(eff[a]+eff[b])/(2*n),
            (eff[a]-eff[b])**2/n**2,mass[0],mass[1],neff[0]/n,neff[1]/n,gate,4*fa*fb/(fa+fb)**2))
        features.append(torch.cat((means[a]+means[b],(means[a]-means[b])**2,*blocks,meta)))
        gates.append(gate);masses.append(torch.stack(mass))
    info=dict(p=torch.stack(axes),c=torch.stack(means),m=torch.stack([torch.stack(r) for r in m]),
        tau=x.new_tensor([[1/len(anchor_ids[a]) if i in anchor_ids[a] else 0. for a in range(4)] for i in range(nrows)]),
        active=torch.tensor([a in active for a in range(4)],device=x.device),support=torch.stack(support),
        neff=torch.stack(eff),supported=torch.tensor(live_jet,device=x.device),
        direction_failures=torch.tensor(bad,device=x.device),lifts=x.new_zeros((),dtype=torch.long),
        ties=x.new_tensor(ties,dtype=torch.long),margins=x.new_tensor(margins),
        y=torch.stack([coord(p)[2] for p in axes]),phi=torch.stack([coord(p)[3] for p in axes]))
    return info,torch.stack(features),torch.stack(gates),torch.stack(masses)


def core(x,vectors,valid,*,alternative=False):
    rows=[single(xx,vv.double(),mm,alternative=alternative) for xx,vv,mm in zip(x,vectors,valid)]
    axes={key:torch.stack([r[0][key] for r in rows]) for key in rows[0][0]}
    return axes,torch.stack([r[1] for r in rows]),torch.stack([r[2] for r in rows]),torch.stack([r[3] for r in rows])


def scalar_kernels(ya,pa,yb,pb,yi,pi,delta):
    da=math.cosh(ya-yi)-math.cos(pa-pi);db=math.cosh(yb-yi)-math.cos(pb-pi)
    opening=math.cosh(ya-yb)-math.cos(pa-pb);epsilon=delta**2/2
    antenna=opening/((da+epsilon)*(db+epsilon));independent=1/(da+epsilon)+1/(db+epsilon)
    return antenna,independent,antenna/independent
