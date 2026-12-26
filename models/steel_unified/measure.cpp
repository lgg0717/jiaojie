// Reuse the two original low-level primitives and extend the geometry descriptor with side evidence.
#include "../steel_v2/fast.cpp"
#include "../contour_fast/scan.cpp"
API int unified(const float* rows,int n,const float* w,const float* profile,
                 const Forest* pos,const Forest* quality,float* result){
    if(n<0||n>K||!rows||!w||!profile||!pos||!quality||!result||!(w[0]<w[2]&&w[1]<w[3]))return -1;
    constexpr int f=8,base=29+4*f;
    if(pos->dim!=base+3*f+24||quality->dim!=base+21)return -2;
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

        }
        for(int order=0;order<2;++order){
            int l=landscape?1-order:order;
            for(int j=0;j<f;++j){
                x[29+f*order+j]=float((local[l][j]+local[l+2][j])*.5);
                x[29+f*(2+order)+j]=float(std::abs(local[l][j]-local[l+2][j]));
            }
        }
        const float* z=profile+16*k;
        float compact[16];
        for(int i=0;i<2;++i){
            int l=landscape?1-i:i;
            for(int j=0;j<4;++j){
                float a=z[4*l+j],b2=z[4*l+8+j];
                compact[4*i+j]=a+b2;
                compact[8+4*i+j]=std::abs(a-b2);
            }
        }
        float* shift=result+5*k;
        for(int l=0;l<4;++l){
            for(int j=0;j<f;++j){
                x[base+j]=float(local[l][j]);
                x[base+f+j]=float(local[Opp[l]][j]);
                x[base+2*f+j]=float((local[Cross[l]][j]+local[Opp[Cross[l]]][j])*.5);
            }
            std::copy_n(z+4*l,4,x+base+3*f);
            std::copy_n(z+4*Opp[l],4,x+base+3*f+4);
            std::copy_n(compact,16,x+base+3*f+8);
            double u=pos->predict(x);
            if(!std::isfinite(u))return -4;
            shift[l]=std::clamp(float(u),-.15f,.15f);
        }
        std::copy_n(compact,16,x+base);
        float mx=0;
        for(int order=0;order<2;++order){
            int l=landscape?1-order:order;
            x[base+16+order]=shift[l]+shift[l+2];
            x[base+18+order]=std::abs(shift[l]-shift[l+2]);
            mx=std::max({mx,std::abs(shift[l]),std::abs(shift[l+2])});
        }
        x[base+20]=mx;
        double q=quality->predict(x);
        if(!std::isfinite(q))return -5;
        shift[4]=float(std::clamp(q,.002,.999));
    }
    return n;
}
