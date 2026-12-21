// Exact extension of a prefix to a robust answer at the fixed review cap.
// A row is validated against every one of the remaining 256 completions.
// Search uses row-specific favorable settings for pruning only.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <cassert>
using namespace std;
constexpr int n=32,h=24,m=5,u=256;
using V=array<int,m>;
struct Row {
 V pad[h+1]{}; // upper bounds on possible sums of differences vs originals
 int base[n],tail[u],r,loss;
};
struct Plan{
 int L,sel; vector<Row> rows; vector<V> path; vector<int> code;
 int idx[n],pc[u],y[h],w[h],cup[h+1][h+1][9],bestfirst[h];
 uint64_t visits=0,leaves=0; int state=-1;
 int check(const Row& a,int d,int p,int value,const V& b) const {
    // If the modified row can decline in some tail even for its best scheduled
    // answers, it cannot be used. All-one/all-zero vectors have zero change.
    if(value-b[a.r]+a.pad[d][a.r]+a.loss<0)return 0;
    int e[m]; for(int s=0;s<m;s++)e[s]=value-b[s]+a.pad[d][s];
    const int *need=cup[d][p];
    // Internal nodes sample tails for pruning. At depth h all tails are used.
    int last=d==h?u:(d+3>=h?18:2);
    for(int j=0;j<last;j++){
        int f=code[j],q=need[pc[f]];
        if(!q)continue;
        int target=q-a.tail[f];
        if(e[0]-rows[0].tail[f]>=target||e[1]-rows[1].tail[f]>=target||
           e[2]-rows[2].tail[f]>=target||e[3]-rows[3].tail[f]>=target||
           e[4]-rows[4].tail[f]>=target)continue;
        return 0;
    }
    return 1;
 }
 int sum(const Row& a,int d) const{
    int v=0;
    for(int j=0;j<d;j++)v+=a.base[j]*y[j];
    return v;
 }
 bool dfs(int d,int p,const V& b){
    visits++;leaves+=d==h;
    int req[m],nr=0;
    for(int s=0;s<m;s++)if(!sel||!check(rows[s],d,p,b[s],b))req[nr++]=s;
    bool ok=nr==0;
    if(!ok){
        // Only a consecutive row change can alter that row's answer.
        int prev[m]={-1,-1,-1,-1,-1};int answer[m]{};
        for(int t=L-1;t>=0;t--){
            int j=0;
            for(;j<nr;j++){
                int r=req[j],id=path[t][r];
                if(id!=prev[r]){
                    auto &a=rows[id];prev[r]=id;
                    answer[r]=check(a,d,p,sum(a,d),b);
                }
                if(!answer[r])break;
            }
            if(j==nr){ok=true;state=t;break;}
        }
    }
    if(!ok)return false;
    if(d==h){
        assert(nr>0);
        copy(y,y+h,w);return true;
    }
    for(int bit: {bestfirst[d],1-bestfirst[d]}){
        y[d]=bit; V q=b;
        if(bit)for(int r=0;r<m;r++)q[r]+=rows[r].base[d];
        if(dfs(d+1,p+bit,q))return true;
    }
    return false;
 }
 Plan(int l,int sel_,const int16_t *B,const int16_t *A,const int32_t *ord):L(l),sel(sel_),path(l){
    copy(ord,ord+n,idx);
    for(int f=0;f<u;f++){pc[f]=__builtin_popcount(f);code.push_back(f);}
    stable_sort(code.begin(),code.end(),[&](int x,int y){return min(pc[x],8-pc[x])<min(pc[y],8-pc[y]);});
    for(int d=0;d<=h;d++)for(int p=0;p<=d;p++)for(int a=0;a<=8;a++){
        int i=p+a,j=p+a+h-d;
        cup[d][p][a]=(min(i*(n-i),j*(n-j))+49)/50;
    }
    for(int i=-1;i<L;i++)for(int r=0;r<m;r++){
        auto a=(i<0?B:A+i*n*m)+r*n;
        if(i>=0 && equal(a,a+n,i? a-n*m : B+r*n)){path[i][r]=i?path[i-1][r]:r;continue;}
        if(i>=0)path[i][r]=rows.size();
        rows.emplace_back(); Row& v=rows.back();v.r=r;
        for(int j=0;j<n;j++)v.base[j]=a[idx[j]];
        for(int s=0;s<m;s++)for(int j=h-1;j>=0;j--)
            v.pad[j][s]=v.pad[j+1][s]+max(0,v.base[j]-B[n*s+idx[j]]);
        v.tail[0]=0;
        for(int f=1;f<u;f++)v.tail[f]=v.tail[f&(f-1)]+v.base[h+__builtin_ctz(f)];
        v.loss=0;
        for(int j=h;j<n;j++)v.loss+=min(0,v.base[j]-B[n*r+idx[j]]);
    }
    for(int j=0;j<h;j++){
        int score=0;for(int r=0;r<m;r++)score+=rows[path.back()[r]].base[j]-rows[r].base[j];
        bestfirst[j]=score>=0;
    }
 }
};
extern "C" void* initplan(int l,int s,const int16_t*b,const int16_t*a,const int32_t*ord){return new Plan(l,s,b,a,ord);}
extern "C" void closeplan(Plan*p){delete p;}
extern "C" int possible(Plan*a,int k,const int32_t*prefix,int32_t*out,int64_t*stats){
    assert(k>=0&&k<=h);a->state=-1;a->visits=a->leaves=0;
    V b{};int p=0;
    for(int i=0;i<k;i++){
        assert(prefix[i]==0||prefix[i]==1);
        a->y[i]=prefix[i];p+=prefix[i];
        for(int j=0;j<m;j++)b[j]+=prefix[i]*a->rows[j].base[i];
    }
    bool ok=a->dfs(k,p,b);
    if(ok)copy(a->w,a->w+h,out);
    stats[0]=a->visits;stats[1]=a->leaves;
    return ok;
}
