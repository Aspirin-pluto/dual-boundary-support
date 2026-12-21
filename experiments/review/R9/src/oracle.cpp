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
constexpr int S=5;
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
struct Audit{
 int n,cols,L; const int16_t *base,*states;
 V on,off,u,ps; Budget budget;
 Audit(int N,int l,const int16_t*b,const int16_t*h,const int8_t*y,int count,double cap):
   n(N),cols(n*S),L(l),base(b),states(h){
   budget.cap=cap;
   for(int i=0;i<n;i++)(y[i]==1?on:y[i]==0?off:u).push_back(i);
   int low=max(1,(int)on.size()),up=min(n-1,n-(int)off.size());
   for(int p=low;p<=up;p++)if(!count||count==p)ps.push_back(p);
   if(ps.empty())throw 2;
   stable_sort(ps.begin(),ps.end(),[&](int p,int q){return abs(n-2*p)<abs(n-2*q);});
 }
 // mode 0 joint, 1 B1, 2 failure of a proposed GO.
 void model(IP &f,const int16_t *h,int mode,int r,int s){
   auto coef=[&](int j,int i)->int{
     if(mode==0)return h[j*n+i]-base[r*n+i];
     if(mode==2)return base[j*n+i]-h[s*n+i];
     // Slot r holds the updated s comparison; the rest force initial worst r.
     return (j==r?h[s*n+i]:base[j*n+i])-base[r*n+i];
   };
   for(int j=0;j<S;j++){
     int sum=0;for(int i:on)sum+=coef(j,i); f.rhs[j]=-sum;
     for(int z=0;z<(int)u.size();z++)f.a[j][z]=coef(j,u[z]);
   }
 }
 bool feasible(IP &f,int p,int mode,int r){
   ++budget.solves;int threshold=(p*(n-p)+49)/50;
   V need=f.rhs;
   for(int j=0;j<S;j++)
     need[j]+=mode==2?1-threshold:(mode==0||j==r?threshold:0);
   V ix(u.size());iota(ix.begin(),ix.end(),0);
   return f.dfs(ix,p-on.size(),need);
 }
 bool possible(const int16_t *h,int mode){
   int m=u.size();
   if(mode==2){
     for(int s=0;s<S;s++){
       IP f(m,budget); model(f,h,2,0,s);
       for(int p:ps)if(feasible(f,p,2,0))return true;
     }return false;
   }
   for(int r=0;r<S;r++){
     if(mode==0){
       IP f(m,budget);model(f,h,0,r,0);
       // Try the within-reference constraint first.
       swap(f.a[0],f.a[r]);swap(f.rhs[0],f.rhs[r]);
       for(int p:ps)if(feasible(f,p,0,r))return true;
     }else{
       V choices=ps;
       for(int z=0;z<S&&!choices.empty();z++){
         int s=(z+r)%S;IP f(m,budget);model(f,h,1,r,s);
         V good;for(int p:choices)if(feasible(f,p,1,r))good.push_back(p);
         choices.swap(good);
       }
       if(!choices.empty())return true;
     }
   }return false;
 }
 // SEARCH: 0,1 -> any plausible improvement; 2 -> any certified usable t.
 int search(int lo,int hi,int mode){
   budget.tick();++budget.regions;
   auto at=[&](int j){return states+(size_t)j*cols;};
   int mid=(lo+hi)/2;
   if(hi-lo>4){
     vector<int16_t> mx(at(lo),at(lo)+cols);
     for(int j=lo+1;j<=hi;j++){
       auto a=at(j);for(int i=0;i<cols;i++)mx[i]=max(mx[i],a[i]);
     }
     if(possible(mx.data(),mode)==(mode==2))return -1;
   }
   if(possible(at(mid),mode)!=(mode==2))return mid;
   if(hi>mid){int v=search(mid+1,hi,mode);if(v!=-1)return v;}
   if(lo<mid)return search(lo,mid-1,mode);
   return -1;
 }
};
extern "C" int test(int n,int l,const int16_t* b,const int16_t* h,const int8_t* y,int count,int mode,double cap,long long* log){
  if(n<2||n>1024||l<1||mode<0||mode>2||cap<=0)return -1;
  try{
    Audit a(n,l,b,h,y,count,cap);int hit=-2;
    try{hit=a.search(0,l-1,mode);}catch(int){return -1;}
    log[0]=a.budget.nodes;log[1]=a.budget.regions;log[2]=a.budget.solves;
    log[3]=hit;return hit>=0?1:0;
  }catch(...){return -1;}
}
