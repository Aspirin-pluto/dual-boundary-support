#include <cmath>
#include <algorithm>
#include <cstdint>
extern "C" void normal(int n,const float* sim,float* out){
 for(int w=0;w<n;w++,sim+=1024*1024,out+=1024*6){
  for(int i=0;i<1024;i++){
   float nb[1024]={};
   const float* row=sim+i*1024;
   for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
    if(!dy&&!dx)continue;
    int h=i/32+dy,t=i%32+dx;
    if(h<0||h>=32||t<0||t>=32)continue;
    int shift=dy*32+dx;
    auto a=sim+(i+shift)*1024;
    for(int j=std::max(0,-shift);j<std::min(1024,1024-shift);j++)nb[j]+=a[j+shift];
   }
   float *o=out+i;
   // Full 8-offset match in the interior. Edges fall back to unconditioned retrieval.
   if(i%32==0||i%32==31||i/32==0||i/32==31){
     float v=1.f-*std::max_element(row,row+1024);
     for(int k=0;k<6;k++)o[1024*k]=v;
     continue;
   }
   float best=-1,neigh=-1,mid=-2,weak=-2,center=0,sel=0;
   for(int j=0;j<1024;j++){
    float b=row[j];best=std::max(best,b);
    if(j<=32||j>=991||j%32==0||j%32==31)continue;
    float c=nb[j]*(1.f/8);
    if(c>neigh){neigh=c;center=b;}
    if(c+b>mid){mid=c+b;sel=b;}
    weak=std::max(weak,b+c*.25f);
   }
   o[0]=1.f-best;
   o[1024]=1.f-neigh;
   o[2048]=1.f-center;
   o[3072]=1.f-(mid-neigh);
   o[4096]=1.f-sel;
   o[5120]=1.f-(weak-.25f*neigh);
  }
 }
}
