// R8: baseline rank rows B are the delivered F, not necessarily A[0].
// All quantities prior to the final normalisation are integer-scaled.
// Each input unit is 1/2 win. Target g(p) = p(n-p)/50.
// Use scale 200, so the tangent at a half-integer has integer coefficients.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <limits>
using namespace std;
extern "C" int frontier8(int n,int L,const int16_t* B,const int16_t* A,const int8_t* z,double *cost){
 if(n<2||n>512||L<=0)return -1;
 int a=0,m=0;vector<int> ids,prior;
 for(int i=0;i<n;i++){
   if(z[i]==1)++a;
   if(z[i]<0){
     ids.push_back(i);
     int v=0;for(int j=0;j<5;j++)v+=B[n*j+i];
     prior.push_back(v);++m;
   }
 }
 if(!m)return -1;
 const int R=5,f=10*(n-1);
 int su[2],sl[2],gu[2],gl[2];
 for(int b=0;b<2;b++){
    int low=a+b,high=low+m-1;
    int twice=clamp(n,2*low,2*high);
    su[b]=4*(n-low-high);sl[b]=4*(n-twice);
    gu[b]=4*low*(n-low);gl[b]=twice*(2*n-twice)+(low*2-twice)*(sl[b]/2);
 }
 const int INF=1000000000;
 using Real=long double;
 vector<Real> S(2*m),G(2*m,numeric_limits<Real>::infinity()),P(2*m),Q(2*m);
 vector<int> up(2*m),dn(2*m),d(m);
 for(int j=0;j<L;j++){
   auto K=A+5*n*j;
   // up accumulates one r over s; dn one s over r.
   fill(Q.begin(),Q.end(),0);
   for(int r=0;r<R;r++){
    fill(up.begin(),up.end(),INF);fill(dn.begin(),dn.end(),-INF);
    for(int s=0;s<R;s++){
      int U=0,V=0;
      for(int i=0;i<n;i++)if(z[i]==1){
          U+=K[s*n+i]-B[r*n+i]; V+=K[r*n+i]-B[s*n+i];
      }
      int u0=U*200-gu[0],u1=U*200-gu[1],l0=V*200-gl[0],l1=V*200-gl[1];
      for(int x=0;x<m;x++){
        int i=ids[x],u=(K[s*n+i]-B[r*n+i])*200,v=(K[r*n+i]-B[s*n+i])*200;
        u0+=max(u-su[0],0);u1+=max(u-su[1],0);
        l0+=min(v-sl[0],0);l1+=min(v-sl[1],0);
      }
      for(int x=0;x<m;x++){
        int i=ids[x],u=(K[s*n+i]-B[r*n+i])*200,v=(K[r*n+i]-B[s*n+i])*200;
        up[x]=min(up[x],u0-max(u-su[0],0));
        up[x+m]=min(up[x+m],u1+min(u,su[1]));
        dn[x]=max(dn[x],l0-min(v-sl[0],0));
        dn[x+m]=max(dn[x+m],l1+max(v,sl[1]));
      }
    }
    for(int x=0;x<2*m;x++){
      Real u=max(0,up[x]),v=min(0,dn[x]);
      S[x]+=u*u;Q[x]+=v*v;
    }
   }
   for(int x=0;x<2*m;x++)G[x]=min(G[x],Q[x]);
 }
 Real ss=0,gg=0;
 for(int x=0;x<m;x++){
   S[x]=S[x]*(f-prior[x])+S[x+m]*prior[x];ss+=S[x];
   G[x]=G[x]*(f-prior[x])+G[x+m]*prior[x];gg+=G[x];
 }
 int idx=-1;Real best=numeric_limits<Real>::infinity();
 for(int x=0;x<m;x++){
   Real v=(ss?S[x]/ss:0)+(gg?G[x]/gg:0);
   cost[ids[x]]=double(v*m);
   if(v<best){idx=ids[x];best=v;}
 }
 return idx;
}
