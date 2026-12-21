// Exact finite-rank decision oracle. Input ranks are doubled, including ties.
// All pruning bounds are integer. Incomplete work returns -1, never a verdict.
#include <algorithm>
#include <numeric>
#include <vector>
#include <ctime>
#include <cstdint>
#include <stdexcept>
#include <cmath>
using namespace std;
constexpr int S=10;
using V=vector<int>;
struct Budget{
  clock_t start=clock(); double cap;
  long long nodes=0,iter=0,regions=0,solves=0;
  void tick(){
    if((++iter%512)==0 && double(clock()-start)/CLOCKS_PER_SEC>cap)throw 1;
  }
};
// Exactly k unknown positives. Negative coefficients are allowed.
// For any nonnegative integer mixture, failure of its top-k sum proves infeasibility.
struct IP{
  int m; V a[S],rhs; Budget &ticks;
  IP(int u,Budget& b):m(u),rhs(S),ticks(b){for(auto &v:a)v.resize(m);}
  bool dfs(const V& ids,int k,const V& need){
    ticks.tick();++ticks.nodes;
    const int n=(int)ids.size();
    if(k==0)return *max_element(need.begin(),need.end())<=0;
    if(k==n){
      for(int r=0;r<S;r++){int z=-need[r];for(int i:ids)z+=a[r][i];if(z<0)return false;}
      return true;
    }
    int split=-1, high=-1;bool plus=true;
    V mix(m,0),ord=ids;
    int required=0, pivot=0;
    for(int t=0;t<S+(n>7?10:2);t++){
      // Test each base row, then integer mixtures of violated rows
      const V* cost;
      if(t<S){pivot=t;cost=&a[t];}
      else{
        if(t==S){fill(mix.begin(),mix.end(),0);required=0;}
        for(int i:ids)mix[i]+=a[pivot][i];
        required+=need[pivot];cost=&mix;
      }
      auto &v=*cost;
      nth_element(ord.begin(),ord.begin()+k,ord.end(),[&](int i,int j){return v[i]>v[j];});
      int slack=-(t<S?need[t]:required);
      for(int j=0;j<k;j++)slack+=v[ord[j]];
      if(slack<0)return false;
      int deficit=0;
      for(int r=0;r<S;r++){
        int e=need[r];for(int j=0;j<k;j++)e-=a[r][ord[j]];
        if(e>deficit){deficit=e;pivot=r;}
      }
      if(!deficit)return true;
      // Forced choices from the least costly possible exchange.
      int lo=v[ord[0]],hi=v[ord[k]];
      for(int j=1;j<k;j++)lo=min(lo,v[ord[j]]);
      for(int j=0;j<n;j++){
        int i=ord[j],gap=j<k?v[i]-hi:lo-v[i];
        if(gap>slack){
          V keep;keep.reserve(n);
          V rem=need;int left=k;
          for(int u=0;u<n;u++){
            int b=ord[u];
            if((u<k?v[b]-hi:lo-v[b])<=slack)keep.push_back(b);
            else if(u<k){--left;for(int r=0;r<S;r++)rem[r]-=a[r][b];}
          }
          return dfs(keep,left,rem);
        }
        int quality=gap*256/(1+slack);
        if(quality>high){high=quality;split=i;plus=j<k;}
      }
    }
    V rest;for(int i:ids)if(i!=split)rest.push_back(i);
    V need1=need;for(int r=0;r<S;r++)need1[r]-=a[r][split];
    if(plus)return dfs(rest,k-1,need1)||dfs(rest,k,need);
    return dfs(rest,k,need)||dfs(rest,k-1,need1);
  }
};
// Post-hoc, stronger decision question. The branch-and-bound routine above
// is copied verbatim from oracle.cpp, with ten rows instead of five.
// For some r, require h_s - B_r >= T and h_s - B_s >= 0 simultaneously.
// All rows use one common binary assignment. p is not supplied.
extern "C" int exists_strict(int n,int l,const int16_t* b,const int16_t* h,const int8_t* y,double cap) {
  if(n<2||n>512||l<1||cap<=0)return -1;
  Budget ticks;ticks.cap=cap;
  V on,u;
  for(int i=0;i<n;i++)if(y[i]<0)u.push_back(i);else if(y[i])on.push_back(i);
  int m=u.size();V idx(m);iota(idx.begin(),idx.end(),0);
  try {
   for(int a=0;a<l;a++){
    auto H=h+5*n*a; ticks.tick();
    bool lost=false;
    for(int s=0;s<5;s++){
      int t=0;
      for(int i:on)t+=H[s*n+i]-b[s*n+i];
      for(int i:u)t+=max(0,H[s*n+i]-b[s*n+i]);
      if(t<0){lost=true;break;}
    }
    if(lost)continue;
    for(int r=0;r<5;r++){
      IP q(m,ticks);
      for(int j=0;j<10;j++){
        int s=j%5,w=j<5?r:s;
        for(int i:on)q.rhs[j]-=H[s*n+i]-b[w*n+i];
        for(int k=0;k<m;k++){int i=u[k];q.a[j][k]=H[s*n+i]-b[w*n+i];}
      }
      for(int k=0;k<=m;k++){
        int p=k+on.size();
        if(!p||p==n)continue;
        V need=q.rhs;
        for(int j=0;j<5;j++)need[j]+=(p*(n-p)+49)/50;
        if(q.dfs(idx,k,need))return 1;
      }
    }
   }
   return 0;
  }catch(...){return -1;}
}
