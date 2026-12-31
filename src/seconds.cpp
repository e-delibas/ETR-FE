// Exact integer-second risk and event intervals. No look-ahead for active trips.
#include <algorithm>
#include <vector>
#include <cmath>
using namespace std;
struct RangeCounts {
 vector<int> left,right;
 void add(int a,int b){if(a<=b){left.push_back(a);right.push_back(b);}}
 void prepare(){sort(left.begin(),left.end());sort(right.begin(),right.end());}
 int at(int a) const{
  if(left.empty()||left.front()>a||right.back()<a)return 0;
  return int(upper_bound(left.begin(),left.end(),a)-left.begin())-
         int(lower_bound(right.begin(),right.end(),a)-right.begin());
 }
};
extern "C" void exact(int n,int m,int K,int cut,int from,int until,int H,
 const int *s,const int *e,const int *o,const int *d,const int *u,
 const int *t,const int *target,double *out){
 const int A=7200;
 vector<int> risk(2*K*A),bg(2*K*A),total(2*A);
 vector<RangeCounts> od(2*K*K);
 auto add=[&](int* x,int l,int r){
   if(l<=r){x[l]++;if(r+1<A)x[r+1]--;}
 };
 for(int j=0;j<n && s[j]<cut;j++){
   int q=2*o[j]+u[j],len=e[j]-s[j];
   int high=min({A-1,len-1,cut-s[j]-H-1});
   add(&risk[q*A],0,high); add(&total[u[j]*A],0,high);
   if(e[j]<cut){
     int low=max(0,len-H);
     add(&bg[(u[j]*K+d[j])*A],low,high);
     od[q*K+d[j]].add(low,high);
   }
 }
 for(auto &x:od)x.prepare();
 for(auto x:{&risk,&bg,&total})
   for(int j=0;j<(int)x->size();j++)if(j%A)(*x)[j]+=(*x)[j-1];
 // Store ordered active indices once per small event batch.
 #pragma omp parallel for schedule(dynamic,8) num_threads(3)
 for(int l=0;l<m;l+=64){
   int r=min(m,l+64);if(t[r-1]<from||t[l]>=until)continue;
   vector<int> pool;
   for(int j=upper_bound(s,s+n,t[l]-A)-s;j<n&&s[j]<=t[r-1];j++)
     if(e[j]>t[l])pool.push_back(j);
   for(int i=l;i<r;i++){
     if(t[i]<from||t[i]>=until)continue;
     auto v=out+6*i;
     fill(v,v+6,0.0);
     int D=target[i];
     for(int j:pool){
       if(s[j]>t[i])break;
       int a=t[i]-s[j];if(a>=A||e[j]<=t[i])continue;
       int q=2*o[j]+u[j],q2=q^1;
       int N=risk[q*A+a],M=risk[q2*A+a];
       int h=od[q*K+D].at(a),g=od[q2*K+D].at(a);
       int b0=bg[(u[j]*K+D)*A+a],b1=bg[((1-u[j])*K+D)*A+a];
       int T=total[u[j]*A+a],U=total[(1-u[j])*A+a];
       double base=1.*b0/max(1,T), pooled=1.*(b0+b1)/max(1,T+U);
       double prior=(g+20.*pooled)/(M+20.);
       double p[2]={(h+20.*base)/(N+20.),(h+20.*prior)/(N+20.)};
       for(int k=0;k<2;k++){
         double* x=v+3*k;
         x[0]+=p[k];x[1]=max(x[1],p[k]);x[2]+=log1p(-min(1.-1e-12,p[k]));
       }
     }
     v[2]=-expm1(v[2]);v[5]=-expm1(v[5]);
   }
 }
}
