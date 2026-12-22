"""Scalar references: exact rational FP32 rounding and enclosed transcendentals.

No Torch/NumPy/native helper is used to derive coordinate allowances. The atan
reference uses alternating rational series and Machin's pi identity. Decimal's
correctly rounded ln/sqrt are enclosed before conversion to binary32.
"""
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction as F
from functools import lru_cache
import math
import struct

TINY=2.0**-149
MAX=F((2**24-1)*2**104)
OVERFLOW=MAX+F(2**103)


def bits(x):return struct.unpack('>I',struct.pack('>f',x))[0]
def value(b):return struct.unpack('>f',struct.pack('>I',b))[0]
def exact(x):return F.from_float(x)


def next32(x,up):
    if not math.isfinite(x):raise ValueError('Unqualified nonfinite FP32 arithmetic')
    if x==0:return TINY if up else -TINY
    b=bits(x)+(1 if (x>0)==up else -1)
    y=value(b)
    if not math.isfinite(y):raise ValueError('Unqualified FP32 overflow enclosure')
    return y


def rn(q):
    """Nearest-even binary32, with exact rational tie/neighbor comparisons."""
    q=F(q)
    if abs(q)>=OVERFLOW:raise ValueError('Unqualified FP32 overflow')
    try:a=struct.unpack('>f',struct.pack('>f',float(q)))[0]
    except OverflowError:a=math.copysign(float(MAX),q)
    if not math.isfinite(a):a=math.copysign(float(MAX),q)
    candidates=[a]
    for up in (False,True):
        try:candidates.append(next32(a,up))
        except ValueError:pass
    best=min(candidates,key=lambda x:(abs(exact(x)-q),bits(x)&1))
    return math.copysign(0.,-1. if q<0 else 1.) if best==0 else best


def expand(lo,hi,steps):
    for _ in range(steps):lo=next32(lo,False);hi=next32(hi,True)
    return lo,hi


def _decimal_bounds(q):
    with localcontext() as c:
        c.prec=90;c.rounding=ROUND_FLOOR;lo=Decimal(q.numerator)/Decimal(q.denominator)
        c.rounding=ROUND_CEILING;hi=Decimal(q.numerator)/Decimal(q.denominator)
    return lo,hi


def transcend(q,operation,ulps):
    q=F(q)
    if operation=='sqrt' and q==0:return (0.,0.)
    if operation=='ln' and q==1:return (0.,0.)
    if q<0 or operation=='ln' and q==0:raise ValueError('Unqualified coordinate transcendental domain')
    lo,hi=_decimal_bounds(q)
    with localcontext() as c:
        c.prec=90
        # Both functions are correctly rounded at this precision. Adjacent
        # decimal numbers enclose their exact results, including endpoint ties.
        a=getattr(lo,operation)().next_minus();b=getattr(hi,operation)().next_plus()
    return expand(rn(F(a)),rn(F(b)),ulps)


def _atan_series(t):
    """Rigorous alternating-series enclosure for |t| <= 1/2."""
    if t==0:return F(0),F(0)
    if t<0:
        a,b=_atan_series(-t);return -b,-a
    if t>F(1,2):raise ValueError('atan series argument reduction')
    total=F(0);power=t;square=t*t;target=t/F(2**180);k=0
    while True:
        total+=power/(2*k+1)
        following=-power*square/(2*k+3)
        if abs(following)<=target:return tuple(sorted((total,total+following)))
        power=-power*square;k+=1


@lru_cache(maxsize=1)
def pi_interval():
    a,b=_atan_series(F(1,5));c,d=_atan_series(F(1,239))
    return 16*a-4*d,16*b-4*c


@lru_cache(maxsize=1)
def _atan_half():return _atan_series(F(1,2))


def atan_interval(t):
    if t<0:
        a,b=atan_interval(-t);return -b,-a
    if t>1:
        a,b=atan_interval(1/t);p,q=pi_interval();return p/2-b,q/2-a
    if t>F(1,2):
        a,b=_atan_half();c,d=_atan_series((2*t-1)/(t+2));return a+c,b+d
    return _atan_series(t)


def phi_bounds(x,y,ulps):
    p,q=pi_interval();sx=math.copysign(1.,x);sy=math.copysign(1.,y)
    if y==0:
        if sx>0:return (math.copysign(0.,sy),)*2
        a=rn((p+q)/2);return (sy*a,)*2
    if x==0:
        a=rn((p+q)/4);return (sy*a,)*2
    a,b=atan_interval(abs(exact(y)/exact(x)))
    if x<0:a,b=p-b,q-a
    if y<0:a,b=-b,-a
    return expand(rn(a),rn(b),ulps)


def coordinate_bounds(px,py,pz,energy,*,sqrt_ulps=1,div_ulps=2,log_ulps=1,atan_ulps=3):
    """Input-derived FP32 program enclosure, never fitted to an observed value."""
    return _bounds_bits(*(bits(a) for a in (px,py,pz,energy)),sqrt_ulps,div_ulps,log_ulps,atan_ulps)


@lru_cache(maxsize=8192)
def _bounds_bits(bx,by,bz,be,sqrt_ulps,div_ulps,log_ulps,atan_ulps):
    # Float tuple keys conflate signed zeros. Cache serialized bits instead.
    px,py,pz,energy=map(value,(bx,by,bz,be))
    x,y,z,e=map(exact,(px,py,pz,energy))
    xx,yy=rn(x*x),rn(y*y)
    # The separate square/reduction program and either multiply-add fusion.
    sums=[rn(exact(xx)+exact(yy)),rn(x*x+exact(yy)),rn(exact(xx)+y*y)]
    pt=(transcend(exact(min(sums)),'sqrt',sqrt_ulps)[0],
        transcend(exact(max(sums)),'sqrt',sqrt_ulps)[1])
    # pt must remain nonnegative even when the sqrt primitive allowance crosses 0.
    pt=(max(0.,pt[0]),pt[1])
    denominator=max(rn(e-z),rn(F(1,10**20)));numerator=rn(2*z)
    if numerator==0:quotient=(numerator,numerator)
    else:quotient=expand(*((rn(exact(numerator)/exact(denominator)),)*2),div_ulps)
    argument=tuple(rn(1+exact(a)) for a in quotient)
    if argument[0]<=0:raise ValueError('Unqualified rapidity log-argument enclosure')
    log=(transcend(exact(argument[0]),'ln',log_ulps)[0],
         transcend(exact(argument[1]),'ln',log_ulps)[1])
    rapidity=tuple(rn(exact(a)/2) for a in log)
    return pt,rapidity,phi_bounds(px,py,atan_ulps)
