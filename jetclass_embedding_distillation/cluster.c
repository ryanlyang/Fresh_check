/* Exclusive C/A for at most 128 capped particles. Reference: HLT_Classification
 * 7712c601ae424c11f8009f82ff481529ca6c8e61, run3_hydra/graphs.py:cluster.
 * No fast-math or fused operations. Physical multisets break equal-distance ties. */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

typedef struct {
    double p[4], y, phi;
    int size, alive;
    uint8_t key[128];
} Node;
typedef struct {double d; int a,b;} Pair;
typedef struct {Node x[255]; Pair q[16385]; int len;} Jet;

static int lex(const void *va,const void *vb) {
    const Node *a=va,*b=vb;
    for(int i=0;i<4;i++){
        if(a->p[i]<b->p[i]) return -1;
        if(a->p[i]>b->p[i]) return 1;
    }
    return 0;
}
static int cmp(const Node *a,const Node *b) {
    int n=a->size<b->size?a->size:b->size;
    int c=memcmp(a->key,b->key,n);
    return c?c:a->size-b->size;
}
static int less(const Jet *t,Pair a,Pair b) {
    if(a.d!=b.d) return a.d<b.d;
    int c=cmp(t->x+a.a,t->x+b.a);
    if(c) return c<0;
    c=cmp(t->x+a.b,t->x+b.b);
    if(c) return c<0;
    return a.a!=b.a?a.a<b.a:a.b<b.b;
}
static double wrap(double x) {return atan2(sin(x),cos(x));}
static int mass(const double *x,double *out) {
    double p2=x[0]*x[0]+x[1]*x[1]+x[2]*x[2], e2=x[3]*x[3];
    if(!isfinite(e2+p2)||x[3]<0||e2-p2 < -1.e-6*fmax(1.,fmax(e2,p2))) return 0;
    *out=sqrt(fmax(e2-p2,0.));
    return 1;
}
static void add(Jet *t,int i) {
    Node *u=t->x+i;
    u->alive=1;
    u->y=0.5*log(fmax(u->p[3]+u->p[2],1.e-12)/fmax(u->p[3]-u->p[2],1.e-12));
    u->phi=atan2(u->p[1],u->p[0]);
    for(int j=0;j<i;j++) {
        Node *w=t->x+j;
        if(!w->alive) continue;
        double dy=u->y-w->y,dp=wrap(u->phi-w->phi);
        int ordered=cmp(w,u)<=0;
        Pair p={dy*dy+dp*dp,ordered?j:i,ordered?i:j};
        int k=++t->len;
        while(k>1 && less(t,p,t->q[k/2])) {t->q[k]=t->q[k/2]; k/=2;}
        t->q[k]=p;
    }
}
static Pair pop(Jet *t) {
    Pair ans=t->q[1], x=t->q[t->len--];
    int i=1;
    while(i*2<=t->len) {
        int j=i*2;
        if(j<t->len && less(t,t->q[j+1],t->q[j])) j++;
        if(!less(t,t->q[j],x)) break;
        t->q[i]=t->q[j]; i=j;
    }
    t->q[i]=x;
    return ans;
}
static int cluster(Jet *t,int n,const double *v,double *f,int16_t *child,double *root) {
    t->len=0;
    double m;
    if(n<1||n>128) return 0;
    for(int i=0;i<n;i++){
        Node *x=t->x+i;
        for(int k=0;k<4;k++) x->p[k]=v[4*i+k]==0.?0.:v[4*i+k];
        if(!mass(x->p,&m)) return 0;
    }
    qsort(t->x,n,sizeof(Node),lex);
    int key=0;
    for(int i=0;i<n;i++) {
        if(i>0 && lex(t->x+i,t->x+i-1)) key++;
        t->x[i].key[0]=(uint8_t)key;
        t->x[i].size=1;
        add(t,i);
    }
    for(int j=0;j<n-1;j++,f+=5,child+=2) {
        Pair p;
        do {if(!t->len) return 0; p=pop(t);}
        while(!t->x[p.a].alive||!t->x[p.b].alive);
        Node *a=t->x+p.a,*b=t->x+p.b,*u=t->x+n+j;
        double pa=hypot(a->p[0],a->p[1]),pb=hypot(b->p[0],b->p[1]);
        if(pa<pb || (pa==pb && cmp(a,b)>0)) {
            Node *temp=a; a=b; b=temp;
            double s=pa; pa=pb; pb=s;
        }
        double dy=b->y-a->y,dp=wrap(b->phi-a->phi),dr=hypot(dy,dp);
        for(int k=0;k<4;k++) u->p[k]=a->p[k]+b->p[k];
        if(!mass(u->p,&m)) return 0;
        f[0]=log(fmax(1.e-8,pb*dr)); f[1]=log(fmax(1.e-8,dr));
        f[2]=log(fmax(1.e-8,pa+pb?pb/(pa+pb):0.)); f[3]=log(fmax(1.e-8,m));
        f[4]=(dy||dp)?atan2(dy,dp)/3.14159265358979323846:0.;
        child[0]=(int16_t)(a-t->x); child[1]=(int16_t)(b-t->x);
        a->alive=b->alive=0;
        int l=0,r=0;
        u->size=a->size+b->size;
        for(int k=0;k<u->size;k++)
            u->key[k]=(r==b->size || (l<a->size && a->key[l]<=b->key[r]))?a->key[l++]:b->key[r++];
        add(t,n+j);
    }
    memcpy(root,t->x[2*n-2].p,4*sizeof(double));
    return 1;
}
#ifdef _WIN32
__declspec(dllexport)
#endif
int jc_cluster(int rows,const int32_t *n,const double *v,double *f,int16_t *child,double *root) {
    Jet t;
    for(int i=0;i<rows;i++) {
        if(!cluster(&t,n[i],v,f,child,root)) return i+1;
        v+=4*n[i]; f+=5*(n[i]-1); child+=2*(n[i]-1); root+=4;
    }
    return 0;
}
