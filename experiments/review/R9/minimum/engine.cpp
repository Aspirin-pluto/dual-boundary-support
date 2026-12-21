// Single-threaded retrospective search. All optimization and pruning are integral.
#include <cstdint>
#include <ctime>
#include <array>
#include <algorithm>
#include <vector>
#include <unordered_map>
#include <numeric>
#include <stdexcept>
using namespace std;
using Bits=uint32_t;
constexpr Bits FULL=~Bits(0);
constexpr int N=32, R=5;
using Rank=array<int16_t,N>;
using Vec=array<int,R>;
using IDs=array<int,R>;
static inline int sizeb(Bits x){ return __builtin_popcount(x); }
static inline int pos(Bits x){ return __builtin_ctz(x); }
static inline Bits bit(int i){ return Bits(1)<<i; }
#define EACH(i,x) for (Bits _m_##i=(x),i=0;_m_##i && ((i=pos(_m_##i)),true);_m_##i&=_m_##i-1)
static inline int threshold(int p){return (p*(N-p)+49)/50;}
struct Timeout{};
struct Clock {
    clock_t start=clock();
    double cap;
    int64_t nodes=0, tests=0;
    void tick(){if((++tests&8191)==0 && (clock()-start)>cap*CLOCKS_PER_SEC)throw Timeout{};}
};
// An action row has to clear the old minimum plus one point for every completion.
// gap[r] = new row rank sum minus old row r rank sum at truth.
// cost[i][r] = decrease in gap[r] when bit i is flipped.
struct Row {
    Vec gap{},cost[N]{};
    int weight[N]{},margin,r;
    Bits harmful=0,single=0;
    unordered_map<Bits,Bits> memo;
    Row(const int16_t* b,const Rank& a,Bits truth,int s):r(s){
        for(int i=0;i<N;i++){
            for(int j=0;j<R;j++){
                int v=a[i]-b[j*N+i];
                if(truth&bit(i))gap[j]+=v;
                cost[i][j]=(truth&bit(i))?v:-v;
            }
            weight[i]=max(0,cost[i][s]);
            if(weight[i])harmful|=bit(i);
        }
        margin=gap[s];
        for(int i=0;i<N;i++){
            int p=sizeb(truth^bit(i));
            if(p==0 || p==N)continue;
            int g=-10000;for(int j=0;j<R;j++)g=max(g,gap[j]-cost[i][j]);
            if(g<threshold(p) || weight[i]>margin)single|=bit(i);
        }
    }
    bool ok(int p)const{return margin>=0 && *max_element(gap.begin(),gap.end())>=threshold(p);}
    // Find a flip subset that makes every gap smaller than T. At any node,
    // gap[j]-remaining[j] is a lower bound under every possible extension.
    Bits counter(Bits undec,Bits flipped,Vec now,Vec remaining,int p,Bits truth,Clock& timer)const{
        timer.tick();
        int worst=-100000,jj=0;
        for(int j=0;j<R;j++){
            if(now[j]-remaining[j]>=6)return 0;
            if(now[j]>worst){worst=now[j];jj=j;}
        }
        if(p>0 && p<N && worst<threshold(p))return flipped;
        if(!undec)return 0;
        int i=-1,v=-10000;
        EACH(h,undec){
            int importance=cost[h][jj]*4;
            for(int j=0;j<R;j++)importance+=min(0,cost[h][j]+worst-now[j]);
            if(importance>v){v=importance;i=h;}
        }
        Vec nxt=now;
        for(int j=0;j<R;j++){
            nxt[j]-=cost[i][j];remaining[j]-=max(0,cost[i][j]);
        }
        Bits rest=undec^bit(i);
        Bits x=counter(rest,flipped|bit(i),nxt,remaining,p+((truth&bit(i))?-1:1),truth,timer);
        if(x)return x;
        return counter(rest,flipped,now,remaining,p,truth,timer);
    }
    Bits fail(Bits U,Bits truth,Clock& timer){
        auto it=memo.find(U);
        if(it!=memo.end())return it->second;
        Vec remaining{};
        EACH(i,U)for(int j=0;j<R;j++)remaining[j]+=max(0,cost[i][j]);
        Bits x=counter(U,0,gap,remaining,sizeb(truth),truth,timer);
        if(memo.size()<65536)memo.emplace(U,x);
        return x;
    }
};
struct Action {
    IDs id;
    int t,mask,lb;
    Bits fixed;
};
struct Solver {
    Clock timer;
    Bits truth;
    vector<Row> rows;
    vector<Action> actions;
    int best=33,cell=-1,mask=0;
    Bits known=FULL;
    int64_t done=0;
    Solver(int ncell,const int16_t* B,const int16_t* A,Bits y,bool sel,double cap):truth(y){
        timer.cap=cap;
        vector<IDs> seen;
        rows.reserve(ncell+10);
        int p=sizeb(y);
        for(int s=0;s<R;s++){
            Rank v;copy_n(B+N*s,N,v.begin());
            rows.emplace_back(B,v,y,s);
        }
        // A row depends only on the local rank state, shared across cells.
        IDs switched{};Rank last[R];
        for(int t=0;t<ncell;t++){
            int must=0,can=0;
            for(int s=0;s<R;s++){
                Rank v;copy_n(A+(t*R+s)*N,N,v.begin());
                if(!t || v!=last[s]){
                    last[s]=v;
                    if(equal(v.begin(),v.end(),B+s*N))switched[s]=s;
                    else{switched[s]=(int)rows.size();rows.emplace_back(B,v,y,s);}
                }
                if(!sel || !rows[s].ok(p))must|=1<<s;
                if(rows[switched[s]].ok(p))can|=1<<s;
            }
            if(must&~can)continue;
            for(int m=must;m<32;m++){
                if((m&must)!=must || (m&~can))continue;
                IDs ids{};Bits fixed=0;
                for(int s=0;s<R;s++){
                    ids[s]=(m>>s&1)?switched[s]:s;
                    fixed|=rows[ids[s]].single;
                }
                actions.push_back({ids,t,m,sizeb(fixed),fixed});
            }
        }
        sort(actions.begin(),actions.end(),[](const Action&a,const Action&b){
            return a.id!=b.id ? a.id<b.id : a.t<b.t;});
        actions.erase(unique(actions.begin(),actions.end(),[](const Action&a,const Action&b){return a.id==b.id;}),actions.end());
        for(auto& a:actions){
            // Global lower bound from each individual paired no-loss quota.
            for(int id:a.id){
                const Row& row=rows[id];int w[N],n=0,need=-row.margin;
                EACH(i,(~a.fixed)&row.harmful){w[n++]=row.weight[i];need+=row.weight[i];}
                sort(w,w+n,greater<int>());
                int k=0;while(need>0)need-=w[k++];
                a.lb=max(a.lb,sizeb(a.fixed)+k);
            }
        }
        stable_sort(actions.begin(),actions.end(),[](const Action&a,const Action&b){return a.lb<b.lb;});
    }
    void record(const Action& a,Bits K){
        if(sizeb(K)<best){best=sizeb(K);known=K;mask=a.mask;cell=a.t;}
    }
    // K already disclosed. D may still be disclosed. Everything else must
    // stay unknown. A paired loss is prevented iff enough cost is removed.
    void branch(const Action& a,Bits K,Bits D){
        timer.tick();timer.nodes++;
        while(true){
            int avail=best-1-sizeb(K);if(avail<0)return;
            Bits force=0,allow=D;
            int votes[N]={};int prefer=-1,maxvote=-1;
            bool violated=false;
            for(int id:a.id){
                const Row& r=rows[id];
                int need=-r.margin;
                EACH(i,(~K)&r.harmful)need+=r.weight[i];
                if(need<=0)continue;
                violated=true;
                int ord[N],n=0;
                EACH(i,D&r.harmful)ord[n++]=i;
                int k=min(n,avail);
                if(!k)return;
                sort(ord,ord+n,[&](int i,int j){return r.weight[i]>r.weight[j];});
                int slack=-need;
                for(int j=0;j<k;j++)slack+=r.weight[ord[j]];
                if(slack<0)return;
                int next=k<n?r.weight[ord[k]]:0;
                int low=(k==avail)?r.weight[ord[k-1]]:0;
                if(low>slack)allow&=r.harmful;
                for(int j=0;j<n;j++){
                    int i=ord[j],w=r.weight[i];
                    if(w>next+slack)force|=bit(i);
                    if(w<low-slack)allow&=~bit(i);
                    votes[i]+=w*256/(1+slack)+1;
                    if(votes[i]>maxvote){prefer=i;maxvote=votes[i];}
                }
            }
            if(force&~allow)return;
            if(force || allow!=D){K|=force;D=allow&~force;continue;}
            if(violated){
                Bits z=bit(prefer);
                branch(a,K|z,D^z);branch(a,K,D^z);return;
            }
            break;
        }
        // All no-loss conditions now hold. Refute W via one bad alternate
        // labeling. Every successful superset of K must hit its flip set.
        Bits winner=0;
        for(int id:a.id){
            Bits witness=rows[id].fail(~K,truth,timer);
            if(!witness)continue;
            Bits rest=witness&D;
            if(!rest)return;
            if(!winner || sizeb(rest)<sizeb(winner))winner=rest;
        }
        if(!winner){record(a,K);return;}
        EACH(i,winner){
            D^=bit(i);branch(a,K|bit(i),D);
            if(best<=sizeb(K)+1 || best<=a.lb)return;
        }
    }
    int run(int64_t *out){
        if(actions.empty())return 0;
        record(actions[0],FULL);
        int lower=0;
        try{
            for(auto& a:actions){
                if(best<=a.lb)break;
                lower=a.lb;
                branch(a,a.fixed,~a.fixed);
                done++;
            }
            lower=best;
        }catch(const Timeout&){}
        out[0]=min(lower,best);out[1]=best;out[2]=cell;out[3]=mask;out[4]=known;
        out[5]=timer.nodes;out[6]=timer.tests;out[7]=actions.size();out[8]=done;
        return 1;
    }
};
extern "C" int solve(int L,const int16_t* B,const int16_t* A,uint32_t y,int sel,double cap,int64_t* out){
    try{return Solver(L,B,A,y,sel,cap).run(out);}catch(...){return -1;}
}
