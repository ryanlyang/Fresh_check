"""Source-derived reference arithmetic; NOT execution of a Delphes/ROOT chain.

The two pinned ParticlePropagator revisions are intentionally kept separate.
This reference is verification-only and is never used to select a convention
from classifier validation accuracy or replace the production observation map.
"""
import math


def propagate(vertex_mm,momentum,charge,variant):
    if variant not in ('pre09','pre12'):raise ValueError('Unknown pinned source hypothesis')
    if charge not in (-1,1):raise ValueError('Synthetic charged fixture requires unit charge')
    x,y,z=(value/1000 for value in vertex_mm)
    px,py,pz=momentum;pt=math.hypot(px,py)
    if pt<.2:raise ValueError('Fixture outside candidate transverse-momentum domain')
    energy=math.sqrt(px*px+py*py+pz*pz+.13957**2)
    c_light=2.99792458e8;gammam=energy*1e9/c_light**2
    omega=charge*3.8/gammam;r=pt/(charge*3.8)*1e9/c_light
    phi0=math.atan2(py,px);xc=x+r*math.sin(phi0);yc=y-r*math.cos(phi0)
    rc=math.hypot(xc,yc)
    if variant=='pre09':
        # Same perigee tangent as that source, but its D0/DZ use ORIGINAL x/y/z.
        pxd=math.copysign(1.,r)*pt*(-yc/rc)
        pyd=math.copysign(1.,r)*pt*(xc/rc)
        d0=(x*pyd-y*pxd)/pt
        dz=z-(x*pxd+y*pyd)/pt*(pz/pt)
    else:
        # Preserve pre12's actual atan + modulo-pi arithmetic, not a silently
        # substituted modern atan2 implementation or a fitted inverse map.
        ratio=-xc/yc if yc else math.copysign(math.inf,-xc*math.copysign(1.,yc))
        td=(phi0-math.atan(ratio))/omega
        pio=abs(math.pi/omega)
        while abs(td)>.5*pio:td-=math.copysign(1.,td)*pio
        phid=phi0-omega*td
        xd=xc-r*math.sin(phid);yd=yc+r*math.cos(phid)
        zd=z+c_light*(pz/energy)*td
        pxd=pt*math.cos(phid);pyd=pt*math.sin(phid)
        d0=(xd*pyd-yd*pxd)/pt;dz=zd
    return dict(d0_mm=d0*1000,dz_mm=dz*1000,
                momentum=[pxd,pyd,pz],charge=charge,variant=variant)


def conditional_prediction(vertex_mm,momentum,charge):
    """Scalar specification of the existing candidate's CONDITIONAL map.

    Tests separately compare this specification to production Torch geometry.
    """
    px,py,pz=momentum;pt=math.hypot(px,py)
    ux,uy=px/pt,py/pt;x=ux*vertex_mm[0]+uy*vertex_mm[1]
    y=uy*vertex_mm[0]-ux*vertex_mm[1];k=.299792458*3.8*charge/(1000*pt)
    a=k*x
    if abs(a)>=.115:raise ValueError('Fixture outside conditional map domain')
    ratio=1+a*a/6+3*a**4/40+5*a**6/112 if abs(a)<1e-3 else math.asin(a)/a
    return [y-k*x*x/(1+math.sqrt(1-a*a)),vertex_mm[2]-(pz/pt)*x*ratio]


def fixtures():
    for charge in (-1,1):
        for pt in (.2,.5,5.,50.):
            for phi in (0.,.7,math.pi/2,math.pi-1e-8,-math.pi+1e-8):
                for cot in (-3.,0.,3.):
                    for vertex in ((0.,0.,0.),(.2,-.4,1.),(3.,-1.,4.),(12.,-6.,5.)):
                        yield dict(vertex_mm=list(vertex),momentum=[pt*math.cos(phi),pt*math.sin(phi),pt*cot],
                                   charge=charge,pt_gev=pt,phi=phi,cot=cot)


def compare():
    records={v:dict(cases=0,max_abs_d0_mm=0.,max_abs_dz_mm=0.,
        max_abs_processed_d0=0.,max_abs_processed_dz=0.,worst=None) for v in ('pre09','pre12')}
    rescale={str(scale):dict(cases=0,max_abs_d0_mm=0.,max_abs_dz_mm=0.) for scale in (.5,1.,2.)}
    for case in fixtures():
        for variant in records:
            observed=propagate(case['vertex_mm'],case['momentum'],case['charge'],variant)
            pred=conditional_prediction(case['vertex_mm'],observed['momentum'],case['charge'])
            errors=[abs(pred[0]-observed['d0_mm']),abs(pred[1]-observed['dz_mm'])]
            row=records[variant];row['cases']+=1
            if errors[0]>row['max_abs_d0_mm']:row['worst']=dict(case,source=observed,predicted=pred)
            for index,name in enumerate(('d0','dz')):
                row['max_abs_'+name+'_mm']=max(row['max_abs_'+name+'_mm'],errors[index])
                row['max_abs_processed_'+name]=max(row['max_abs_processed_'+name],
                    abs(math.tanh(pred[index])-math.tanh(observed[name+'_mm'])))
        # Isolate the effect of a hypothetical direction-preserving PF rescale.
        # These are NOT measured JetClass rescale distributions or tolerances.
        observed=propagate(case['vertex_mm'],case['momentum'],case['charge'],'pre12')
        for scale_text,row in rescale.items():
            scale=float(scale_text)
            if case['pt_gev']*scale<.2:continue
            pred=conditional_prediction(case['vertex_mm'],[scale*x for x in observed['momentum']],case['charge'])
            row['cases']+=1
            for index,name in enumerate(('d0','dz')):
                row['max_abs_'+name+'_mm']=max(row['max_abs_'+name+'_mm'],abs(pred[index]-observed[name+'_mm']))
    if records['pre12']['max_abs_d0_mm']>1e-7 or records['pre12']['max_abs_dz_mm']>1e-7:
        raise ValueError('Conditional map failed the source-derived pre12 fixtures')
    if records['pre09']['max_abs_d0_mm']<1e-3:
        raise ValueError('Fixture failed to distinguish the historical observation definitions')
    return dict(passed=True,scope='Source-derived Python arithmetic, not compiled Delphes/ROOT execution',
        source_hypotheses=records,hypothetical_pf_rescale=rescale,
        dataset_convention_identified=False,authorizes_training=False,
        note='Pre12 agreement does not identify the producer of the released dataset. '
             'Rescale sweep is sensitivity evidence, not an observed detector error model.')
