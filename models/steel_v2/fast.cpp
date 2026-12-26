// Serial batch-one translation of the standard multi-label detector NMS and the sparse edge estimator.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <numeric>
#if defined(_WIN32)
# define API extern "C" __declspec(dllexport)
#else
# define API extern "C" __attribute__((visibility("default")))
#endif
namespace {
struct Row {
    float l,t,r,b,p,c;
    int index;
};
struct Box {
    float l,t,r,b,area;
    explicit Box(const Row& v){
        float d=v.c*7680.f;
        l=v.l+d;t=v.t+d;r=v.r+d;b=v.b+d;
        area=(r-l)*(b-t);
    }
    bool suppress(const Box& v) const {
        float w=std::min(r,v.r)-std::max(l,v.l);
        if(w<=0) return false;
        float h=std::min(b,v.b)-std::max(t,v.t);
        if(h<=0) return false;
        float a=w*h;
        return a/(area+v.area-a)>.70f;
    }
};
}
API int suppress(const float* data,int nc,int n,float *rows,int32_t* indices){
    if(!data||!rows||!indices||nc<2||nc>10||n<1||n>100000)return -1;
    try{
        std::vector<Row> detections;
        detections.reserve(512);
        for(int i=0;i<n;i++){
            for(int c=0;c<nc;c++){
                const float p=data[(4+c)*n+i];
                if(p<=.001f)continue;
                if(!std::isfinite(p)||p>1.f)return -2;
                float x=data[i],y=data[i+n],w=.5f*data[i+2*n],h=.5f*data[i+3*n];
                if(!std::isfinite(x+y+w+h)||!(w>0&&h>0))return -2;
                detections.push_back({x-w,y-h,x+w,y+h,p,float(c),i});
            }
        }
        std::stable_sort(detections.begin(),detections.end(),[](const Row& a,const Row& b){return a.p>b.p;});
        std::vector<Box> kept;
        kept.reserve(300);
        int pos=0;
        for(const auto& d:detections){
            if(pos==30000 || kept.size()==300) break;
            ++pos;
            Box b(d);
            bool ok=true;
            for(const auto& prev:kept)if(prev.suppress(b)){ok=false;break;}
            if(ok){
                int j=int(kept.size());
                float* t=rows+6*j;
                t[0]=d.l;t[1]=d.t;t[2]=d.r;t[3]=d.b;t[4]=d.p;t[5]=d.c;
                indices[j]=d.index;
                kept.push_back(b);
            }
        }
        return int(kept.size());
    }catch(...){return -3;}
}

namespace {
constexpr int K=24;
constexpr int MaxF=55;
constexpr int MaxB=29+4*MaxF;
constexpr int MaxS=MaxB+3*MaxF;
constexpr double Normal[11]={-.30,-.2,-.125,-.075,-.025,.025,.075,.125,.20,.30,.45};
constexpr int Cross[4]={1,0,3,2};
constexpr int Opp[4]={2,3,0,1};

inline double sq(double v){return v*v;}
inline double pixel(const uint8_t* img,double x,double y,int axis){
    x=std::clamp(x-.5,0.,199.);
    y=std::clamp(y-.5,0.,199.);
    int a=int(x),b=std::min(a+1,199),c=int(y),d=std::min(c+1,199);
    const double u=x-a,v=y-c;
    int stepX=axis?200:1,stepY=axis?1:200;
    const uint8_t *i=img+c*stepY,*j=img+d*stepY;
    return (1-v)*((1-u)*i[a*stepX]+u*i[b*stepX])+v*((1-u)*j[a*stepX]+u*j[b*stepX]);
}
void stripe(const uint8_t* im,const float* w,const float* b,const double* widths,int l,double* out){
    int g=l%2,h=1-g;
    double x=200./(w[g+2]-w[g]),y=200./(w[h+2]-w[h]);
    double x0=(double(b[l])-w[g])*x,y0=(double(b[h])-w[h])*y;
    double sx=widths[l]*x*(l>1?-1.:1.),sy=widths[h]*y;
    double z[11][11],m=0.,var=0.;
    for(int i=0;i<11;++i)for(int j=0;j<11;++j){
        double shift=.075+.085*j;
        if(j==10)shift=.925;
        z[i][j]=pixel(im,x0+sx*Normal[i],y0+sy*shift,g);
    }
    for(int j=0;j<11;++j){
        double bias=z[0][j],gradient=z[1][j]-bias;
        for(int i=0;i<11;++i){
            z[i][j]=z[i][j]-bias-gradient*((Normal[i]+.3)*10.);
            m+=z[i][j];
        }
    }
    m/=121.;
    for(int i=0;i<11;++i)for(int j=0;j<11;++j)var+=sq(z[i][j]-m);
    const double norm=4+std::sqrt(var/121.);
    double inner[11]={};
    for(int i=0;i<11;++i){
        double a=0,q=0;
        for(int j=0;j<11;++j){
            z[i][j]/=norm;
            a+=z[i][j];
            if(i>=5)inner[j]+=z[i][j];
        }
        a/=11.;
        for(int j=0;j<11;++j)q+=sq(z[i][j]-a);
        out[i]=std::abs(a);
        out[11+i]=std::sqrt(q/11.);
    }
    int peak=0;
    for(int i=0;i<10;++i){
        double a=0,d=0;
        for(int j=0;j<11;++j){
            double v=z[i+1][j]-z[i][j];
            a+=v;d+=std::abs(v);
        }
        out[22+i]=d/11.;
        out[32+i]=std::abs(a/11.);
        if(d/11.>out[22+peak])peak=i;
    }
    double bias=0,spread=0;
    for(double& v:inner){v/=6.;bias+=v;}
    bias/=11.;
    for(double v:inner)spread+=sq(v-bias);
    out[42]=std::sqrt(spread/11.);out[43]=std::abs(bias);out[44]=out[26];
    out[45]=peak/9.;out[46]=std::log(norm);
}
struct Forest {
    const int32_t* roots;
    const int32_t* nodes;
    const double* values;
    int count,n,dim;
    double bias;
    double predict(const float* x) const {
        double result=bias;
        for(int i=0;i<count;++i){
            int pos=roots[i];
            for(int step=0;step<32;++step){
                if(pos<0||pos>=n)return NAN;
                const int32_t* here=nodes+3*pos;
                int j=here[0];
                if(j<0){result+=values[2*pos+1];break;}
                if(j>=dim || step==31)return NAN;
                pos=here[x[j]<=values[2*pos]?1:2];
            }
        }
        return result;
    }
};
}

API int estimate(const float* rows,int n,const float* w,const uint8_t* img,
                 const Forest* pos,const Forest* quality,float* result){
    if(n<0||n>K||!rows||!w||!pos||!quality||!result||!(w[0]<w[2]&&w[1]<w[3]))return -1;
    int f=img?MaxF:8,base=29+4*f;
    if(pos->dim!=base+3*f||quality->dim!=base+5)return -2;
    for(int k=0;k<n;++k){
        const float* b=rows+6*k;
        double p=b[4];
        if(p<.008f) return k;
        int cat=int(b[5]);
        if(cat<0 || cat>=10)return -3;
        double width[4],dist[4],margin[4],fraction[4],local[4][MaxF];
        float x[MaxS];
        for(int l=0;l<4;++l){
            const int g=l%2;
            width[l]=std::max(1.,double(b[g+2])-b[g]);
            const double extent=w[g+2]-w[g],d=(double(b[l])-w[l])*(l>1?-1.:1.);
            margin[l]=std::clamp(d/width[l],-1.,2.);
            dist[l]=std::clamp(d/extent,-.5,1.);
            fraction[l]=width[l]/extent;
        }
        bool landscape=width[0]>width[1];
        double own=0,other=0,claim=0,same=0,rival=0,previous=0;
        const double area=(double(b[2])-b[0])*(double(b[3])-b[1]);
        for(int j=0;j<n;++j){
            const float* a=rows+6*j;
            double prob=a[4];
            double inter=std::max(0.,double(std::min(b[2],a[2]))-std::max(b[0],a[0]))*
                         std::max(0.,double(std::min(b[3],a[3]))-std::max(b[1],a[1]));
            double iou=inter/((double(a[2])-a[0])*(double(a[3])-a[1])+area-inter+1.e-8);
            if(j<k)previous=std::max(previous,iou);
            if(int(a[5])==cat){
                claim+=prob;
                own=std::max(own,prob);
                if(j<k)same=std::max(same,iou);
            }else{
                other=std::max(other,prob);
                rival=std::max(rival,iou*prob);
            }
        }
        const double lo=std::min(width[0],width[1]),hi=std::max(width[0],width[1]);
        double info[]={p,std::log(p),hi/lo,double(landscape),double(k),own,other,p-own,p-other,same,rival,
                      previous,claim,fraction[0],fraction[1],lo,hi,*std::min_element(margin,margin+4),
                      *std::max_element(margin,margin+4)};
        std::copy(info,info+19,x);
        for(int i=0;i<10;++i)x[19+i]=float(i==cat);
        for(int l=0;l<4;++l){
            double* a=local[l];
            a[0]=margin[l];a[1]=dist[l];a[2]=fraction[l];a[3]=width[l];
            a[4]=double((l%2==0)!=landscape);a[5]=l%2;
            a[6]=std::min(margin[l],margin[Opp[l]]);
            a[7]=margin[Opp[l]]-margin[l];
            if(img)stripe(img,w,b,width,l,a+8);
        }
        for(int order=0;order<2;++order){
            int l=landscape?1-order:order;
            for(int j=0;j<f;++j){
                x[29+f*order+j]=float((local[l][j]+local[l+2][j])*.5);
                x[29+f*(2+order)+j]=float(std::abs(local[l][j]-local[l+2][j]));
            }
        }
        float* shift=result+5*k;
        for(int l=0;l<4;++l){
            for(int j=0;j<f;++j){
                x[base+j]=float(local[l][j]);
                x[base+f+j]=float(local[Opp[l]][j]);
                x[base+2*f+j]=float((local[Cross[l]][j]+local[Opp[Cross[l]]][j])*.5);
            }
            double u=pos->predict(x);
            if(!std::isfinite(u))return -4;
            shift[l]=std::clamp(float(u),-.15f,.15f);
        }
        float mx=0;
        for(int order=0;order<2;++order){
            int l=landscape?1-order:order;
            x[base+order]=shift[l]+shift[l+2];
            x[base+2+order]=std::abs(shift[l]-shift[l+2]);
            mx=std::max({mx,std::abs(shift[l]),std::abs(shift[l+2])});
        }
        x[base+4]=mx;
        double q=quality->predict(x);
        if(!std::isfinite(q))return -5;
        shift[4]=float(std::clamp(q,.002,.999));
    }
    return n;
}
