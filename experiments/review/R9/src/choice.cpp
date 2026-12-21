// Is there any completion and any selective setting attaining the joint goal?
// Root a is one initial row used as a threshold. Each row may clear that
// threshold either at baseline or after correction. For a successful witness
// choose the better of the two row actions, which also ensures no loss.
#include "oracle.cpp"
struct Select {
 int n,L; const int16_t *b,*h;
 V on,u,ks;Budget timer;
 Select(int n_,int l,const int16_t*B,const int16_t*H,const int8_t*y,double cap):n(n_),L(l),b(B),h(H){
   timer.cap=cap;
   for(int i=0;i<n;i++){if(y[i]==1)on.push_back(i);if(y[i]<0)u.push_back(i);}
   for(int k=0;k<=(int)u.size();k++)if(k+on.size()>0&&k+on.size()<(size_t)n)ks.push_back(k);
   stable_sort(ks.begin(),ks.end(),[&](int i,int j){return abs(n-2*(i+(int)on.size()))<abs(n-2*(j+(int)on.size()));});
 }
 bool check(const int16_t*H){
  const int m=(int)u.size();V ix(m);iota(ix.begin(),ix.end(),0);
  for(int r=0;r<S;r++){
    int best=0;
    for(int i:on)best+=H[r*n+i]-b[r*n+i];
    for(int i:u)best+=max(0,H[r*n+i]-b[r*n+i]);
    if(best<=0)continue;
    // Each branch has a (known offset, vector of unknown coefficients).
    V coeff[2*S],tops[2*S];int known[2*S]={};
    for(int j=0;j<2*S;j++){
      int s=j%S;const int16_t*x=(j<S?b:H)+s*n;
      for(int i:on)known[j]+=x[i]-b[r*n+i];
      for(int i:u)coeff[j].push_back(x[i]-b[r*n+i]);
      V temp=coeff[j];sort(temp.rbegin(),temp.rend());
      tops[j]={known[j]};for(int v:temp)tops[j].push_back(tops[j].back()+v);
    }
    IP f(m,timer);
    for(int k:ks){
      int p=k+(int)on.size(),g=(p*(n-p)+49)/50,req=0,opt=0;
      bool bad=false;
      for(int s=0;s<S;s++){
        bool a=tops[s][k]>=g,c=tops[S+s][k]>=g;
        if(!a&&!c){bad=true;break;}
        if(!a)req|=1<<s;
        if(a&&c)opt|=1<<s;
      }
      if(bad)continue;
      for(int extra=opt;;extra=(extra-1)&opt){
        int mask=req|extra;
        for(int s=0;s<S;s++){
          int j=s+S*((mask>>s)&1);f.a[s]=coeff[j];f.rhs[s]=g-known[j];
        }
        if(f.dfs(ix,k,f.rhs))return true;
        if(!extra)break;
      }
    }
  }
  return false;
 }
 bool dfs(int lo,int hi){
   timer.tick();int mid=(lo+hi)/2;
   auto row=[&](int j){return h+(size_t)j*S*n;};
   if(hi-lo>4){
     vector<int16_t> mx(row(lo),row(lo)+S*n);
     for(int j=lo+1;j<=hi;j++)for(int i=0;i<S*n;i++)mx[i]=max(mx[i],row(j)[i]);
     if(!check(mx.data()))return false;
   }
   return check(row(mid))||(hi>mid&&dfs(mid+1,hi))||(lo<mid&&dfs(lo,mid-1));
 }
};
extern "C" int possible_selection(int n,int l,const int16_t* b,const int16_t* a,const int8_t* y,double cap){
 if(n<2||l<1||n>512||cap<=0)return -1;
 try {Select q(n,l,b,a,y,cap);return q.dfs(0,l-1);}catch(...){return -1;}
}
