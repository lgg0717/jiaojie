// Synchronous whole-image resampling of fixed ranked detections. No detector code.
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cmath>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
// r[k] is the rank of the kth TP (one-based). At a recall plateau the
// last FP preceding the next TP never exceeds its precision.
static double integrate(std::vector<int>& r,int n,int ng,bool project,std::vector<double>& env){
    const int m=int(r.size())-1;
    if(ng<=0||m>ng) return -1.;
    if(m==0)return !project&&n==0 ? .5 : 0.;
    env.resize(m+2);
    env[m+1]=0;
    for(int i=m;i>=1;--i) env[i]=std::max(env[i+1],double(i)/r[i]);
    env[0]=1;
    double sum=0, maxrec=double(m)/ng;
    for(int ix=0;ix<100;++ix){
        const double x=ix*.01;
        double y=0;
        if(x>=maxrec){
            if(project) break;
            y=(double(m)/n)*(1-x)/(1-maxrec);
        } else {
            int i=int(x*ng);
            if(double(i)/ng>x)--i;
            if(double(i+1)/ng<=x)++i;
            const double a=double(i)/ng,b=double(i+1)/ng;
            const double u=(r[i]+1==r[i+1])?env[i]:env[i+1];
            y=u+(env[i+1]-u)*((x-a)/(b-a));
        }
        sum+=y*(ix==0?.5:1.);
    }
    return sum*.01;
}
extern "C" API int ap_draws(int nd,int nf,int nr,int nt,const uint16_t* samples,
         const int32_t* labels,const int32_t* ids,const int8_t* status,
         int project,double* out){
    std::vector<int> rank(nr+1),hits,skip;
    std::vector<double> env;
    std::vector<std::vector<int>> tp(nt),ignored(nt);
    for(int k=0;k<nt;k++)for(int i=0;i<nr;i++){
        int a=status[k*nr+i];
        if(a==1)tp[k].push_back(i);
        if(a==-2)ignored[k].push_back(i);
    }
    for(int j=0;j<nd;j++){
        const auto w=samples+j*nf;
        int ng=0;
        for(int i=0;i<nf;i++)ng+=int(w[i])*labels[i];
        for(int i=0;i<nr;i++)rank[i+1]=rank[i]+int(w[ids[i]]);
        for(int k=0;k<nt;k++){
            hits.clear();hits.push_back(0);
            int loss=0;size_t ptr=0;
            for(int i:tp[k]){
                while(ptr<ignored[k].size()&&ignored[k][ptr]<i)
                    loss+=w[ids[ignored[k][ptr++]]];
                for(int pos=rank[i]+1;pos<=rank[i+1];pos++)hits.push_back(pos-loss);
            }
            while(ptr<ignored[k].size())loss+=w[ids[ignored[k][ptr++]]];
            double v=integrate(hits,rank[nr]-loss,ng,project,env);
            if(!std::isfinite(v)||v<0||v>1)return 1;
            out[j*nt+k]=v;
        }
    }
    return 0;
}
