#include "shower_tree_v1.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Vec=std::array<double,4>;
using Clock=std::chrono::steady_clock;
constexpr double EPS=1e-6;
struct Kin {double pt,y,phi,m;};
double wrap(double x){return std::atan2(std::sin(x),std::cos(x));}
Kin kin(const Vec&v){
    double p2=v[0]*v[0]+v[1]*v[1];
    Kin k{std::sqrt(std::max(0.,p2)),.5*(std::log(std::max(EPS,v[3]+v[2]))-std::log(std::max(EPS,v[3]-v[2]))),
        p2>EPS*EPS?std::atan2(v[1],v[0]):0.,std::sqrt(std::max(0.,v[3]*v[3]-v[0]*v[0]-v[1]*v[1]-v[2]*v[2]))};
    if(!std::isfinite(k.pt)||!std::isfinite(k.y)||!std::isfinite(k.phi)||!std::isfinite(k.m))throw std::runtime_error("Nonfinite derived kinematics");
    return k;
}
double dist(const Kin&a,const Kin&b){double y=a.y-b.y,p=wrap(a.phi-b.phi);return y*y+p*p;}
struct Pair {double d;int a,b;bool operator>(const Pair&o)const{return d>o.d || (d==o.d && std::make_pair(a,b)>std::make_pair(o.a,o.b));}};
struct Builder {
    int n,next,root;ShowerTree&o;
    std::vector<Vec> v;std::vector<Kin> k;std::vector<std::vector<int>> mem,ch;
    std::vector<bool> active,valid;
    Builder(int N,ShowerTree&O):n(N),next(N),root(-1),o(O),v(255),k(255),mem(255),ch(255),active(255,false),valid(N,false){}
    auto leafkey(int i)const{return std::make_tuple(v[i][3],v[i][0],v[i][1],v[i][2]);}
    bool leafless(int a,int b)const{return leafkey(a)<leafkey(b)||(leafkey(a)==leafkey(b)&&a<b);}
    bool less(int a,int b)const{
        const auto&A=mem[a];const auto&B=mem[b];
        for(size_t i=0;i<std::min(A.size(),B.size());++i){auto x=leafkey(A[i]),y=leafkey(B[i]);if(x!=y)return x<y;}
        return A.size()!=B.size()?A.size()<B.size():a<b;
    }
    void geometry(const double*raw,const uint8_t*mask){
        std::priority_queue<Pair,std::vector<Pair>,std::greater<Pair>> heap;
        std::set<int> alive;
        for(int i=0;i<n;++i)if(mask[i]){
            valid[i]=true;for(int c=0;c<4;++c){double x=raw[4*i+c];if(!std::isfinite(x))throw std::runtime_error("Nonfinite valid vector");v[i][c]=x==0?0:x;}
            if(v[i][3]<0)throw std::runtime_error("Negative constituent energy");
            k[i]=kin(v[i]);mem[i]={i};active[i]=true;alive.insert(i);
        }
        if(alive.empty())throw std::runtime_error("Empty jet");
        auto push=[&](int a,int b){double d=dist(k[a],k[b]);if(!std::isfinite(d))throw std::runtime_error("Distance overflow");
            heap.push(Pair{d,std::min(a,b),std::max(a,b)});++o.distance_calls;++o.heap_pushes;};
        for(int a:alive)for(int b:alive)if(a<b)push(a,b);
        auto clean=[&](){while(!heap.empty()&&(!active[heap.top().a]||!active[heap.top().b])){heap.pop();++o.heap_pops;++o.stale_pops;}};
        while(alive.size()>1){
            clean();if(heap.empty())throw std::runtime_error("Missing live pair");
            double d=heap.top().d,band=d+std::ldexp(1.,-40)*std::max(1.,d);
            std::array<int,255> uf;std::iota(uf.begin(),uf.end(),0);
            auto find=[&](int a){while(uf[a]!=a)a=uf[a];return a;};
            do{Pair p=heap.top();heap.pop();++o.heap_pops;
                if(active[p.a]&&active[p.b])uf[find(p.a)]=find(p.b);else ++o.stale_pops;
                clean();
            }while(!heap.empty()&&heap.top().d<=band);
            std::map<int,std::vector<int>> groups;
            for(int a:alive)groups[find(a)].push_back(a);
            std::vector<std::vector<int>> merge;
            for(auto &g:groups)if(g.second.size()>1)merge.push_back(g.second);
            auto mergedkey=[&](const std::vector<int>&g){std::vector<decltype(leafkey(0))> key;
                for(int a:g)for(int m:mem[a])key.push_back(leafkey(m));std::sort(key.begin(),key.end());return key;};
            std::sort(merge.begin(),merge.end(),[&](const auto&a,const auto&b){return mergedkey(a)<mergedkey(b);});
            std::vector<int> created;
            for(auto &g:merge){
                int p=next++;if(p>=2*n-1)throw std::runtime_error("Node capacity exceeded");
                std::sort(g.begin(),g.end(),[&](int a,int b){return less(a,b);});ch[p]=g;
                for(int c:g){o.parent[c]=p;mem[p].insert(mem[p].end(),mem[c].begin(),mem[c].end());active[c]=false;alive.erase(c);}
                std::sort(mem[p].begin(),mem[p].end(),[&](int a,int b){return leafless(a,b);});
                for(int m:mem[p])for(int c=0;c<4;++c)v[p][c]+=v[m][c];
                k[p]=kin(v[p]);created.push_back(p);
            }
            for(int p:created)for(int a:alive)push(p,a);
            for(size_t a=0;a<created.size();++a)for(size_t b=a+1;b<created.size();++b)push(created[a],created[b]);
            for(int p:created){alive.insert(p);active[p]=true;}
        }
        root=*alive.begin();o.root=root;o.used=next;o.internals=next-n;
    }
    void describe(){
        std::vector<int> stack{root};
        while(!stack.empty()){int p=stack.back();stack.pop_back();for(int c:ch[p]){o.depth[c]=o.depth[p]+1;stack.push_back(c);}}
        for(int i=n;i<next;++i)for(int c:ch[i])o.height[i]=std::max(o.height[i],o.height[c]+1);
        std::vector<int> leaves;for(int i=0;i<n;++i)if(valid[i])leaves.push_back(i);
        std::sort(leaves.begin(),leaves.end(),[&](int a,int b){return leafless(a,b);});
        double totalpt=0,totalIE=0;for(int i:leaves)totalpt+=k[i].pt;for(int i=n;i<next;++i)totalIE+=v[i][3];
        double eroot=v[root][3];int count=leaves.size(),e=0;
        for(int i=0;i<2*n-1;++i){
            o.child_offsets[i]=e;
            for(int m:mem[i])o.membership[i][m/64]|=uint64_t(1)<<(m%64);
            for(int c=0;c<4;++c)o.vectors[i][c]=v[i][c];
            if(mem[i].empty())continue;
            int ar=ch[i].size(),num=mem[i].size();double entropy=0,ss=0,maxdist=0;
            for(int c:ch[i]){double f=v[i][3]>0?v[c][3]/v[i][3]:double(mem[c].size())/num;
                if(f>0)entropy-=f*std::log(f);ss+=f*f;maxdist=std::max(maxdist,dist(k[c],k[i]));}
            if(ar)entropy/=std::log(ar);
            double fraction=totalpt>0?k[i].pt/totalpt:double(num)/count;
            std::array<double,16> f{std::log(std::min(1.,std::max(std::exp(-12.),fraction))),std::log1p(k[i].m),
                std::asinh(k[i].y-k[root].y),std::sin(wrap(k[i].phi-k[root].phi)),std::cos(wrap(k[i].phi-k[root].phi)),
                std::log1p(num)/std::log(129.),std::log1p(o.depth[i])/std::log(128.),std::log1p(o.height[i])/std::log(128.),
                std::log1p(ar)/std::log(129.),ar?0.:1.,eroot>0?v[i][3]/eroot:double(num)/count,std::log1p(maxdist),entropy,
                k[i].m/(v[i][3]+EPS),ss,ar>2?1.:0.};
            for(int c=0;c<16;++c){if(!std::isfinite(f[c])||std::abs(f[c])>std::numeric_limits<float>::max())throw std::runtime_error("Physical descriptor overflow");o.physical[i][c]=f[c];}
            if(ar)o.node_weights[i]=totalIE>0?.5/o.internals+.5*v[i][3]/totalIE:1./o.internals;
            double pti=0;for(int m:mem[i])pti+=k[m].pt;
            for(int c:ch[i]){
                o.children[e]=c;double ptc=0;for(int m:mem[c])ptc+=k[m].pt;double pc=double(mem[c].size())/num;
                std::array<double,8> ef{v[i][3]>0?v[c][3]/v[i][3]:pc,pti>0?ptc/pti:pc,pc,std::asinh(k[c].y-k[i].y),
                    std::sin(wrap(k[c].phi-k[i].phi)),std::cos(wrap(k[c].phi-k[i].phi)),std::log1p(dist(k[c],k[i])),k[c].m/(v[i][3]+EPS)};
                for(int z=0;z<8;++z){if(!std::isfinite(ef[z])||std::abs(ef[z])>std::numeric_limits<float>::max())throw std::runtime_error("Edge descriptor overflow");o.edge_physical[e][z]=ef[z];}
                o.edge_weights[e]=o.node_weights[i]/ar;++e;
            }
        }
        o.child_offsets[2*n-1]=e;o.edges=e;
        for(int i=0;i<n;++i)o.energy_weights[i]=valid[i]?(eroot>0?v[i][3]/eroot:1./count):0.;
    }
    void schedule(){
        int I=o.internals;if(!I){o.final_root_unary=-1;return;}
        std::vector<std::map<int,int>> adj(I);std::vector<int> unary(I);std::iota(unary.begin(),unary.end(),0);
        int ne=0,nu=I;std::set<int> alive;for(int i=0;i<I;++i)alive.insert(i);
        for(int p=n;p<next;++p)for(int c:ch[p])if(c>=n){int a=p-n,b=c-n;o.mode_endpoints[ne][0]=a;o.mode_endpoints[ne][1]=b;adj[a][b]=adj[b][a]=ne++;}
        auto order=[&](std::vector<int> x){std::sort(x.begin(),x.end(),[&](int a,int b){return less(a+n,b+n);});return x;};
        auto transpose=[&](int e,int a,int b){return o.mode_endpoints[e][0]!=a || o.mode_endpoints[e][1]!=b;};
        auto append=[&](ShowerEvent ev){if(o.events>=126)throw std::runtime_error("Event capacity exceeded");o.schedule[o.events++]=ev;};
        int r=root-n;
        for(int round=0;round<16&&alive.size()>1;++round){
            std::vector<int> leaves;for(int b:alive)if(b!=r&&adj[b].size()==1)leaves.push_back(b);leaves=order(leaves);
            std::vector<int> parents;for(int b:leaves)parents.push_back(adj[b].begin()->first);parents=order(parents);parents.erase(std::unique(parents.begin(),parents.end()),parents.end());
            std::map<int,int> out;for(int a:parents)out[a]=nu++;
            for(int b:leaves){auto edge=*adj[b].begin();int a=edge.first,e=edge.second;
                append(ShowerEvent{round,0,b,a,-1,unary[b],unary[a],out[a],e,-1,-1,int(transpose(e,a,b)),0});}
            for(int b:leaves){int a=adj[b].begin()->first;adj[a].erase(b);adj[b].clear();alive.erase(b);}for(auto p:out)unary[p.first]=p.second;
            std::vector<int> cand;for(int b:alive)if(b!=r&&adj[b].size()==2)cand.push_back(b);cand=order(cand);
            std::set<int> forbidden;std::vector<int> selected;
            for(int b:cand)if(!forbidden.count(b)){selected.push_back(b);for(auto p:adj[b])forbidden.insert(p.first);}
            std::vector<ShowerEvent> events;
            for(int b:selected){std::vector<int> endpoints;for(auto p:adj[b])endpoints.push_back(p.first);endpoints=order(endpoints);int a=endpoints[0],c=endpoints[1],e1=adj[b][a],e2=adj[b][c];
                if(ne>=252)throw std::runtime_error("Bridge capacity exceeded");o.mode_endpoints[ne][0]=a;o.mode_endpoints[ne][1]=c;
                ShowerEvent ev{round,1,b,a,c,unary[b],-1,-1,e1,e2,ne++,int(transpose(e1,a,b)),int(transpose(e2,b,c))};events.push_back(ev);append(ev);}
            for(auto ev:events){adj[ev.a].erase(ev.b);adj[ev.c].erase(ev.b);adj[ev.b].clear();alive.erase(ev.b);}
            for(auto ev:events)adj[ev.a][ev.c]=adj[ev.c][ev.a]=ev.enew;
            if(leaves.empty()&&selected.empty())throw std::runtime_error("Contraction stalled");
        }
        if(alive.size()!=1||*alive.begin()!=r||nu>2*I-1||ne>2*I-2)throw std::runtime_error("Contraction capacity/round bound");
        o.unary_versions=nu;o.mode_edges=ne;o.final_root_unary=unary[r];
    }
};
}
extern "C" uint64_t shower_tree_size_v1(){return sizeof(ShowerTree);}
extern "C" int32_t shower_tree_batch_v1(uint32_t abi,uint32_t input_size,int32_t batch,int32_t n,const double*v,const uint8_t*mask,ShowerTree*out,uint64_t bytes,int32_t workers,ShowerStatus*status){
    if(!status)return 1;
    *status=ShowerStatus{SHOWER_ABI,sizeof(ShowerStatus),0,-1,{0}};
    auto fail=[&](int code,int jet,const std::string&msg){status->code=code;status->jet=jet;std::strncpy(status->message,msg.c_str(),511);return code;};
    if(abi!=SHOWER_ABI||input_size!=sizeof(ShowerTree)||batch<1||batch>512||n<1||n>128||workers<1||workers>4||!v||!mask||!out||bytes<uint64_t(batch)*sizeof(ShowerTree))return fail(1,-1,"Invalid ABI, dimensions, pointers or output capacity");
    std::mutex mutex;int first=0;
    auto work=[&](int worker){for(int j=worker;j<batch;j+=workers){try{
        out[j]=ShowerTree{};auto&o=out[j];o.abi=SHOWER_ABI;o.size=sizeof(ShowerTree);o.n=n;std::fill(std::begin(o.parent),std::end(o.parent),-1);
        Builder b(n,o);auto start=Clock::now();b.geometry(v+j*n*4,mask+j*n);b.describe();auto sched=Clock::now();b.schedule();auto end=Clock::now();
        o.build_nanoseconds=std::chrono::duration_cast<std::chrono::nanoseconds>(sched-start).count();o.schedule_nanoseconds=std::chrono::duration_cast<std::chrono::nanoseconds>(end-sched).count();
    }catch(const std::exception&e){std::lock_guard<std::mutex> lock(mutex);if(!first){first=2;fail(2,j,e.what());}}
     catch(...){std::lock_guard<std::mutex> lock(mutex);if(!first){first=3;fail(3,j,"Unknown C++ exception");}}}};
    try{std::vector<std::thread> threads;
        try{for(int w=1;w<workers;++w)threads.emplace_back(work,w);work(0);}
        catch(...){for(auto&t:threads)if(t.joinable())t.join();throw;}
        for(auto&t:threads)t.join();}
    catch(const std::exception&e){return fail(4,-1,e.what());}
    return first;
}
