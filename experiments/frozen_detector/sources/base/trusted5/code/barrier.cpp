#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdint>
constexpr int N=1024,S=32;
struct Forest {
 int parent[N],birth[N],weight[N],ord[N],l[11][2*N],depth[2*N];
 float cost[2*N];
 int root(int u){while (parent[u]!=u){parent[u]=parent[parent[u]];u=parent[u];}return u;}
 void build(const float* x){
  std::iota(ord,ord+N,0);std::sort(ord,ord+N,[&](int i,int j){return x[i]>x[j];});
  std::fill(parent,parent+N,-1);int z=N;
  for(int id:ord){
   parent[id]=birth[id]=id;weight[id]=1;cost[id]=x[id];
   for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
    int u=id/S+dy,v=id%S+dx;if(u<0||u>=S||v<0||v>=S)continue;
    int other=u*S+v;if(parent[other]<0)continue;
    int a=root(id),b=root(other);if(a==b)continue;
    if(weight[a]<weight[b])std::swap(a,b);
    parent[b]=a;weight[a]+=weight[b];
    l[0][birth[a]]=l[0][birth[b]]=z;cost[z]=x[id];birth[a]=z++;
   }
  }
  l[0][z-1]=z-1;depth[z-1]=0;
  for(int i=z-2;i>=0;i--)depth[i]=depth[l[0][i]]+1;
  for(int j=1;j<11;j++)for(int i=0;i<z;i++)l[j][i]=l[j-1][l[j-1][i]];
 }
 float link(int a,int b){
  if(depth[a]<depth[b])std::swap(a,b);
  int d=depth[a]-depth[b];
  for(int k=0;d>0;k++,d>>=1)if(d&1)a=l[k][a];
  if(a==b)return cost[a];
  for(int k=10;k>=0;k--)if(l[k][a]!=l[k][b]){a=l[k][a];b=l[k][b];}
  return cost[l[0][a]];
 }
};
extern "C" void saddles(int count,const float *x,const int16_t *j,const int16_t *k,float *v,float *w){
 Forest f;
 for(int h=0;h<count;h++){
  f.build(x+h*N);
  for(int i=0;i<N;i++){int a=h*N+i;v[a]=f.link(i,j[a]);w[a]=f.link(i,k[a]);}
 }
}
