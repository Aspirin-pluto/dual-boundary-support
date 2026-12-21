// Independent existential audit for a fixed cap. The partial vector contains
// only the k observations already made. The first cap coordinates are the
// only coordinates the policy can disclose. No production code is linked.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <ctime>
#include <numeric>
#include <vector>

namespace {
constexpr int R=5,N=32,MAX_U=256;
// Each bound is at most n*(2n-2) in magnitude for n<=32.
// For a branch, the unknown scheduled labels are relaxed separately for
// each contrast. No relaxation is used to assert positive feasibility.
struct Bound {
    int16_t a[R][R], b[R][R], safe[R];
};
struct Hidden {
    int16_t a[R],b[R],p;
};
struct Scope {
    int n,cap,k,nu,fixed,mode,ns;
    int16_t cut[N+1][N+1];
    const int16_t* b;
    std::array<int,MAX_U> probes;
    Hidden hidden[MAX_U];
    Bound loss[N][2];
    int ask[N];
    uint64_t nodes=0,leaves=0,excluded=0,checks=0;
    uint32_t solution=0;
    bool timeout=false;
    clock_t until;
    void init(int size,int c,int prefix,int v,const int16_t* baseline,double seconds){
        n=size;cap=c;k=prefix;mode=v;b=baseline;nu=1<<(n-cap);
        until=std::clock()+static_cast<clock_t>(seconds*CLOCKS_PER_SEC);
        // An all-positive or all-negative completion imposes no test. All
        // row sums are equal there, so threshold zero is exactly vacuous.
        auto minwins=[&](int p){return (p*(n-p)+49)/50;};
        for(int p=0;p<=n;p++)for(int m=0;p+m<=n;m++)
            cut[p][m]=std::min(minwins(p),minwins(p+m));
        for(int u=0;u<nu;u++){
            hidden[u].p=__builtin_popcount((unsigned)u);
            for(int s=0;s<R;s++){
                int y=0;
                for(int j=cap;j<n;j++)if(u>>(j-cap)&1)y+=b[s*n+j];
                hidden[u].b[s]=y;
            }
            probes[u]=u;
        }
        std::swap(probes[1],probes[nu-1]);
    }
    bool valid(const Bound& C,const bool* ok,int p,int m,int u){
        checks++;
        const Hidden& h=hidden[u];
        const int need=cut[p+h.p][m];
        // r ranges over every possible baseline minimizer for this u.
        // Its own row must meet the threshold. Tied minima remain possible.
        for(int r=0;r<R;r++){
            int br=h.b[r];
            if(need>0 && (!ok[r] || C.a[r][r]+h.a[r]-br<need))continue;
            bool pass=true;
            for(int s=0;s<R;s++){
                int baseline=C.b[r][s]+h.b[s]-br;
                if(baseline<0){pass=false;break;}
                if(mode && baseline>=need)continue;
                if(!ok[s] || C.a[r][s]+h.a[s]-br<need){pass=false;break;}
            }
            if(pass)return true;
        }
        return false;
    }
    bool search(const Bound& C,int m,int p,uint32_t answers){
        nodes++;
        if((nodes&65535)==0 && std::clock()>until){timeout=true;return false;}
        if(!m)leaves++;
        bool ok[R];
        for(int i=0;i<R;i++){
            ok[i]=C.safe[i]>=0;
            if(!mode && !ok[i]){excluded+=uint64_t(1)<<m;return false;}
        }
        // Every tested outside labeling is a necessary comparison. At a
        // leaf all of them are mandatory. Testing fewer at an internal
        // node only makes the search less aggressive, never approximate.
        int tests=m ? std::min(nu,(m<=2?12:4)) : nu;
        for(int t=0;t<tests;t++){
            if(!valid(C,ok,p,m,probes[t])){
                std::swap(probes[0],probes[t]);
                excluded+=uint64_t(1)<<m;
                return false;
            }
        }
        if(!m){
            // The mask of all universally safe updated rows dominates every
            // other permissible fixed mask on all outside assignments.
            solution=answers;
            return true;
        }
        int j=ask[m-1];
        for(int bit=0;bit<2;bit++){
            const Bound& drop=loss[j][bit];
            Bound child;
            for(int r=0;r<R;r++){
                child.safe[r]=C.safe[r]-drop.safe[r];
                for(int s=0;s<R;s++){
                    child.a[r][s]=C.a[r][s]-drop.a[r][s];
                    child.b[r][s]=C.b[r][s]-drop.b[r][s];
                }
            }
            if(search(child,m-1,p+bit,answers|(uint32_t(bit)<<j)))return true;
            if(timeout)return false;
        }
        return false;
    }
    bool state(const int16_t* a,const int8_t* labels){
        Bound root{};
        uint32_t mask=0;int known=0;
        int priority[N]={};
        for(int j=0;j<cap;j++){
            if(j<k){known+=labels[j]; mask|=uint32_t(labels[j])<<j;}
            auto upper=[&](int v){return j<k?v*int(labels[j]):std::max(0,v);};
            for(int r=0;r<R;r++){
                int d=a[r*n+j]-b[r*n+j];
                root.safe[r]+=upper(d);
                priority[j]+=32*std::abs(d);
                for(int bit=0;bit<2;bit++)loss[j][bit].safe[r]=upper(d)-bit*d;
                for(int s=0;s<R;s++){
                    int f=a[s*n+j]-b[r*n+j];
                    int g=b[s*n+j]-b[r*n+j];
                    root.a[r][s]+=upper(f);root.b[r][s]+=upper(g);
                    priority[j]+=std::abs(f)+std::abs(g);
                    for(int bit=0;bit<2;bit++){
                        loss[j][bit].a[r][s]=upper(f)-bit*f;
                        loss[j][bit].b[r][s]=upper(g)-bit*g;
                    }
                }
            }
        }
        for(int s=0;s<R;s++)for(int j=cap;j<n;j++)
            root.safe[s]+=std::min(0,int(a[s*n+j]-b[s*n+j]));
        for(int u=0;u<nu;u++)for(int s=0;s<R;s++){
            int w=0;
            for(int j=cap;j<n;j++)if(u>>(j-cap)&1)w+=a[s*n+j];
            hidden[u].a[s]=w;
        }
        // A search heuristic within the existential quantifier. The set
        // of positions disclosed by the policy remains fixed throughout.
        std::iota(ask,ask+cap-k,k);
        std::sort(ask,ask+cap-k,[&](int i,int j){
            return priority[i]!=priority[j]?priority[i]<priority[j]:i>j;
        });
        return search(root,cap-k,known,mask);
    }
};
}
extern "C" int audit_horizon(int n,int cap,int k,int mode,int states,
    const int16_t* a,const int16_t* b,const int8_t* labels,
    uint64_t* stats,double seconds){
    if(cap>=n || n>32 || n-cap>8 || cap<1 || k<0 || k>cap || states<1)return -3;
    Scope scope;
    scope.init(n,cap,k,mode,b,seconds);
    int found=-1;
    for(int j=0;j<states;j++){
        if(scope.state(a+j*R*n,labels)){found=j;break;}
        if(scope.timeout){found=-2;break;}
    }
    stats[0]=scope.nodes;stats[1]=scope.leaves;stats[2]=scope.excluded;
    stats[3]=scope.checks;stats[4]=scope.solution;
    return found;
}
