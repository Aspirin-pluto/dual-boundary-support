// Choose one label by comparing lower bounds on retained and changed rows.
// Unscaled ranks are integer twice-midranks. No fitted weights.
#include <algorithm>
#include <vector>
#include <cmath>
#include <limits>
#include <cstdint>
using namespace std;
extern "C" int direct(int n,int L,const int16_t* B,const int16_t*A,const int8_t*z,double* cost){
 const int R=5, INF=10000000;
 int p=0;vector<int> id,wt;
 for(int i=0;i<n;i++){
   p+=z[i]==1;
   if(z[i]>=0)continue;
   id.push_back(i);int t=0;for(int r=0;r<R;r++)t+=B[n*r+i];
   wt.push_back(t);
 }
 int m=id.size(),w=2*m; if(m==0)return -1;
 vector<int> floors(R*w,-INF),ceilings(R*R*w),u(w),lo(w),stable(w),mn(w),H(w),hi(w);
 vector<long long> go(w,(long long)1<<55),stop(w,0),now(w);
 int ta[2],tb[2];for(int b=0;b<2;b++){
  int low=max(1,p+b),high=min(n-1,p+b+m-1);
  int v=clamp(n/2,low,max(low,high));
  ta[b]=(v*(n-v)+49)/50;
  tb[b]=(min(low*(n-low),high*(n-high))+49)/50;
 }
 auto bound=[&](const int16_t*x,const int16_t*y){
   int a=0,b=0;
   for(int i=0;i<n;i++)if(z[i]){
     int v=x[i]-y[i];
     if(z[i]==1){a+=v;b+=v;}
     else{a+=min(v,0);b+=max(v,0);}
   }
   for(int j=0;j<m;j++){
    int v=x[id[j]]-y[id[j]];
    lo[j]=a-min(v,0);lo[j+m]=a+max(v,0);
    u[j]=b-max(v,0);u[j+m]=b+min(v,0);
   }
 };
 for(int s=0;s<R;s++)for(int r=0;r<R;r++){
   bound(B+n*s,B+n*r);
   for(int j=0;j<w;j++){
     ceilings[(s*R+r)*w+j]=u[j];
     floors[s*w+j]=max(floors[s*w+j],lo[j]);
   }
 }
 vector<int> tops(R*w);
 for(int k=0;k<L;k++){
   fill(tops.begin(),tops.end(),INF);fill(now.begin(),now.end(),0);
   const auto C=A+k*n*R;
   for(int s=0;s<R;s++){
     fill(mn.begin(),mn.end(),-INF);
     for(int r=0;r<R;r++){
       bound(C+n*s,B+n*r);
       for(int j=0;j<w;j++){
         tops[r*w+j]=min(tops[r*w+j],max(u[j],ceilings[(s*R+r)*w+j]));
         mn[j]=max(mn[j],lo[j]);
         if(s==r)stable[j]=lo[j];
       }
     }
     for(int j=0;j<w;j++){
       int g=ta[j/m];
       int deficit=max(0,min(g-floors[s*w+j],max(g-mn[j],-stable[j])));
       now[j]+=(long long)deficit*deficit;
     }
   }
   for(int j=0;j<w;j++){
     go[j]=min(go[j],now[j]);
     for(int r=0;r<R;r++){
       int remaining=max(0,1+tops[r*w+j]-tb[j/m]);
       stop[j]+=(long long)remaining*remaining;
     }
   }
 }
 long long gsum=0,ssum=0;
 for(int j=0;j<m;j++){
   int f=10*(n-1)-wt[j];
   go[j]=go[j]*f+go[m+j]*wt[j];stop[j]=stop[j]*f+stop[m+j]*wt[j];
   gsum+=go[j];ssum+=stop[j];
 }
 int best=0;auto value=[&](int j){
   return (__int128)go[j]*max(ssum,1LL)+(__int128)stop[j]*max(gsum,1LL);
 };
 for(int j=0;j<m;j++){cost[id[j]]=(double)value(j);if(value(j)<value(best))best=j;}
 return id[best];
}
