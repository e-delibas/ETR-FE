#include <algorithm>
#include <vector>
#include <unordered_map>
#include <cmath>
using namespace std;
struct Law {
 vector<int> surv,risk_table; unordered_map<int,vector<int>> marks,hit_table;
 void add(int dur,int d){surv.push_back(dur); if(d>=0) marks[d].push_back(dur);}
 void prepare(bool dense,int H){
  sort(surv.begin(),surv.end());
  if(!surv.empty()){
   risk_table.assign(7200,0);size_t k=0;
   for(int a=0;a<7200;a++){while(k<surv.size()&&surv[k]<=a)k++;risk_table[a]=int(surv.size()-k);}
  }
  for(auto &x:marks){
   sort(x.second.begin(),x.second.end());
   if(dense){auto &v=hit_table[x.first];v.assign(7200,0);
    for(int T:x.second){int lo=max(0,T-H),hi=min(7199,T-1);if(lo<=hi){v[lo]++;if(hi+1<7200)v[hi+1]--;}}
    for(int a=1;a<7200;a++)v[a]+=v[a-1];
   }
  }
 }
 pair<double,double> count(int a,int H,int d) const {
  double risk=risk_table.empty()?0:risk_table[a],hit=0.;
  if(!hit_table.empty()){auto f=hit_table.find(d);return {risk,f==hit_table.end()?0.:double(f->second[a])};}
  auto f=marks.find(d);
  if(f!=marks.end()){auto &v=f->second;hit=upper_bound(v.begin(),v.end(),a+H)-upper_bound(v.begin(),v.end(),a);}
  return {risk,hit};
 }
};
int stratum(int s){return 6*((s/86400+3)%7>=5)+(s%86400)/14400;}
extern "C" void mobility(int n,int m,int K,int cut,int from,int until,int H,
 const int *s,const int *e,const int *o,const int *d,const int *u,
 const int *t,const int *target,double *out){
 const int A=7200;
 vector<Law> fine(24*K),pool(2*K),global(2);
 for(int j=0;j<n&&s[j]+A+H<cut;j++){
  int q=2*o[j]+u[j],len=min(A+H+1,e[j]-s[j]),D=e[j]<cut?d[j]:-1;
  fine[12*q+stratum(s[j])].add(len,D);pool[q].add(len,D);global[u[j]].add(len,D);
 }
 for(auto *v:{&fine,&pool,&global})for(auto &l:*v)l.prepare(v==&global,H);
 #pragma omp parallel for schedule(dynamic,4) num_threads(4)
 for(int l=0;l<m;l+=128){
  int r=min(m,l+128);if(t[r-1]<from||t[l]>=until)continue;
  vector<int> active;
  for(int j=upper_bound(s,s+n,t[l]-A)-s;j<n&&s[j]<=t[r-1];j++)if(e[j]>t[l])active.push_back(j);
  for(int i=l;i<r;i++){
   if(t[i]<from||t[i]>=until)continue;
   auto v=out+3*i;fill(v,v+3,0.);
   for(int j:active){
    if(s[j]>t[i])break;
    int a=t[i]-s[j];if(a>=A||e[j]<=t[i])continue;
    int q=2*o[j]+u[j],D=target[i];
    auto [r0,h0]=global[u[j]].count(a,H,D);
    auto [r1,h1]=pool[q].count(a,H,D);
    auto [r2,h2]=fine[12*q+stratum(s[j])].count(a,H,D);
    double p0=h0/max(1.,r0),p1=(h1+20*p0)/(r1+20),p=(h2+20*p1)/(r2+20);
    v[0]+=p;v[1]=max(v[1],p);v[2]+=log1p(-min(1.-1e-12,p));
   }
   v[2]=-expm1(v[2]);
  }
 }
}
