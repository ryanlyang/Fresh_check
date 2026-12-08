#include "../part_ev_shower_grammar/csrc/shower_tree_v1.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
int main(){
    std::mt19937_64 rng(917);std::uniform_real_distribution<double>d(-3.,3.);
    for(int n: {1,2,3,17,64,128})for(int kind=0;kind<5;++kind){
        constexpr int B=7;std::vector<double> v(B*n*4);std::vector<uint8_t>m(B*n,1);std::vector<ShowerTree>a(B),b(B);ShowerStatus st{};
        for(int i=0;i<B*n;++i){
            if(kind==0||kind==4){v[4*i]=d(rng);v[4*i+1]=d(rng);v[4*i+2]=d(rng);v[4*i+3]=10.;}
            else if(kind==1){v[4*i]=1.;v[4*i+3]=2.;}
            if(kind==3)m[i]=(i%n==n-1);
            if(kind==4)m[i]=((rng()%3)!=0||i%n==n-1);
        }
        assert(shower_tree_batch_v1(1,sizeof(ShowerTree),B,n,v.data(),m.data(),a.data(),sizeof(ShowerTree)*B,1,&st)==0);
        assert(shower_tree_batch_v1(1,sizeof(ShowerTree),B,n,v.data(),m.data(),b.data(),sizeof(ShowerTree)*B,4,&st)==0);
        assert(shower_tree_validate_batch_v1(1,sizeof(ShowerTree),B,a.data(),sizeof(ShowerTree)*B,&st)==0);
        assert(shower_tree_validate_batch_v1(1,sizeof(ShowerTree),B,b.data(),sizeof(ShowerTree)*B,&st)==0);
        for(int j=0;j<B;++j){
            assert(a[j].root==b[j].root&&a[j].internals==b[j].internals&&a[j].events==b[j].events);
            assert(a[j].distance_calls<=2u*n*n);int leaves=0;for(int i=0;i<n;++i)leaves+=m[j*n+i]!=0;
            assert(a[j].edges==leaves+a[j].internals-1);
            for(int i=0;i<2*n-1;++i){
                assert(a[j].parent[i]==b[j].parent[i]);
                assert(a[j].membership[i][0]==b[j].membership[i][0]&&a[j].membership[i][1]==b[j].membership[i][1]);
                for(int c=0;c<4;++c)assert(a[j].vectors[i][c]==b[j].vectors[i][c]);
            }
        }
        assert(shower_tree_batch_v1(1,sizeof(ShowerTree),B,n,v.data(),m.data(),a.data(),1,4,&st)==1);
        assert(shower_tree_validate_batch_v1(1,sizeof(ShowerTree),B,a.data(),1,&st)==1);
        auto damaged=a;
        damaged[0].n=2147483647;
        assert(shower_tree_validate_batch_v1(1,sizeof(ShowerTree),B,damaged.data(),sizeof(ShowerTree)*B,&st)!=0);
        damaged=a;
        if(damaged[0].events){damaged[0].schedule[0].round=2147483647;
            assert(shower_tree_validate_batch_v1(1,sizeof(ShowerTree),B,damaged.data(),sizeof(ShowerTree)*B,&st)!=0);}
    }
    std::cout<<"Native ABI random/mask/tie/thread/capacity sanitizer harness passed\n";
}
