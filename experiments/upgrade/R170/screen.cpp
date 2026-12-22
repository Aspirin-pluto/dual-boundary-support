// Necessary conditions for the *continuous* per-tail convex hull.
// All sums bounded by 32*62 per row. No floating point rejection.
#include <array>
#include <algorithm>
#include <cstdint>
using namespace std;
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
static constexpr int N=32;
extern "C" EXPORT void screen(const int *base,const int *obs,int k,const int *changes,const int *js,int size,int *result,int *force){
 int h=24-k; int p=0;
 for(int i=0;i<k;i++)p+=obs[i];
 int cnt[256];cnt[0]=0;
 for(int u=1;u<256;u++)cnt[u]=1+cnt[u&(u-1)];
 for(int b=0;b<size;b++){
   int j=js[b];const int *A=changes+b*160;
   int D[25][24]={},tail[25][256],mx[25],c[25];
   for(int a=0;a<25;a++){
     int v[32],ix=a/5,iy=a%5;
     for(int i=0;i<N;i++)v[i]=A[N*ix+i]-base[N*iy+i];
     int w=0;
     for(int i=0;i<k;i++)w+=v[i]*obs[i];
     c[a]=(ix==iy)?0:-9999;
     int vec[24];
     for(int i=0;i<h;i++)D[a][i]=vec[i]=v[k+i];
     if(j>0 && j<h)nth_element(vec,vec+j,vec+h,greater<int>());
     mx[a]=0;for(int i=0;i<j;i++)mx[a]+=vec[i];
     tail[a][0]=w;
     for(int u=1;u<256;u++)tail[a][u]=tail[a][u&(u-1)]+v[24+__builtin_ctz((unsigned)u)];
     if(ix==iy)c[a]=-*min_element(tail[a],tail[a]+256);
   }
   int stop=0;
   for(int u=0;u<256;u++){
     int P=p+j+cnt[u];if(!P||P==32)continue;
     int q=(P*(32-P)+49)/50, n=0, last=0;
     for(int s=0;s<5;s++){
       bool ok=true;
       for(int a=s;a<25;a+=5)if(tail[a][u]+mx[a]<q){ok=false;break;}
       if(ok){last=s;if(++n>=2)break;}
     }
     if(!n){stop=1;break;}
     if(n==1)for(int a=last;a<25;a+=5)c[a]=max(c[a],q-tail[a][u]);
   }
   // Simultaneous forced inequalities on the common x. Sum with
   // nonnegative weights. Exact top-j support function on the hypersimplex.
   if(!stop){
     int list[25],m=0;
     for(int a=0;a<25;a++)if(c[a]>-9999){
       int lo=0;for(int i=0;i<h;i++)lo+=min(0,D[a][i]);
       if(lo<c[a])list[m++]=a;
     }
     int S[24]={},want=0,ind[24]; for(int i=0;i<h;i++)ind[i]=i;
     for(int it=0;it<100;it++){
       int got=0;
       if(j>0 && j<h)nth_element(ind,ind+j,ind+h,[&](int i,int l){return S[i]>S[l];});
       for(int r=0;r<j;r++)got+=S[ind[r]];
       if(got<want){stop=2;break;}
       int w=0,l=-1;
       for(int i=0;i<m;i++){
         int a=list[i];int d=c[a];for(int r=0;r<j;r++)d-=D[a][ind[r]];
         if(d>w){w=d;l=a;}
       }
       if(l<0)break;
       for(int i=0;i<h;i++)S[i]+=D[l][i];want+=c[l];
     }
   }
   result[b]=stop;copy(c,c+25,force+b*25);
 }
}
