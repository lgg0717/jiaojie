// Batch-one implementation of the frozen 1D encoder. Weights are ordered to vectorize output channels.
#include "measure.cpp"
namespace {
inline float silu(float x){return x/(1.f+std::exp(-x));}
template<int I, int O>
const float* conv(const float* x,float* y,const float* data){
    const float* bias=data+3*I*O;
    for(int t=0;t<37;t++){
        float out[O];
        std::copy_n(bias,O,out);
        int base=(t==0?I:0);
        int end=(t==36?2:3)*I;
        for(int i=base;i<end;i++){
            float v=x[(t-1)*I+i];
            for(int o=0;o<O;++o)out[o]+=v*data[i*O+o];
        }
        for(int j=0;j<O;j++)y[t*O+j]=silu(out[j]);
    }
    return bias+O;
}
template<int I,int O,bool act=true>
const float* linear(const float* x,float* y,const float* data){
    const float* bias=data+I*O;
    float out[O];
    std::copy_n(bias,O,out);
    for(int i=0;i<I;i++)for(int j=0;j<O;j++)out[j]+=x[i]*data[i*O+j];
    for(int j=0;j<O;j++)y[j]=act?silu(out[j]):out[j];
    return bias+O;
}
}
API int encode_sides(const float* data,int size,const float* prof,const float* rows,
                     const float* w,int n,float* dest){
    if(n<0||n>24||!data||!prof||!rows||!w||!dest||size!=400+784+392+4800+528+34)return -1;
    for(int k=0;k<n;k++){
        const float* box=rows+6*k;
        bool landscape=box[2]-box[0]>box[3]-box[1];
        float feature[4][72],margin[4],ratio[4];
        const float* head=nullptr;
        for(int s=0;s<4;s++){
            int d=landscape?(s^1):s;
            int j=d%2;
            float len=std::max(.01f,box[j+2]-box[j]);
            margin[s]=(box[d]-w[d])*(s<2?1.f:-1.f)/len;
            ratio[s]=std::log(std::max(.005f,len/(w[j+2]-w[j])));
            const float* strip=prof+(2*k+s%2)*37*8;
            float x[37*8],a[37*16],b[37*16];
            for(int i=0;i<37;i++)std::copy_n(strip+(s<2?i:36-i)*8,8,x+i*8);
            auto z=conv<8,16>(x,a,data);
            z=conv<16,16>(a,b,z);
            head=conv<16,8>(b,x,z);
            for(int i=0;i<9;i++)for(int c=0;c<8;c++){
                float v=0;
                for(int j2=0;j2<5;j2++)v+=x[(4*i+j2)*8+c];
                feature[s][9*c+i]=v/5.f;
            }
        }
        for(int s=0;s<4;s++){
            int opp=(s+2)%4;
            float x[149],a[32],b[16],y[2];
            std::copy_n(feature[s],72,x);
            std::copy_n(feature[opp],72,x+72);
            x[144]=std::clamp(margin[s],-.5f,.5f);
            x[145]=std::clamp(margin[opp],-.5f,.5f);
            x[146]=ratio[s];x[147]=ratio[s^1];x[148]=float(s%2);
            auto z=linear<149,32>(x,a,head);
            z=linear<32,16>(a,b,z);
            if(linear<16,2,false>(b,y,z)!=data+size)return -2;
            float d=.18f*std::tanh(y[0])+std::clamp(-margin[s],0.f,.25f);
            float sigma=.01f+.08f*(y[1]>20.f?y[1]:std::log1p(std::exp(y[1])));
            if(!std::isfinite(d+sigma))return -3;
            float* t=dest+16*k+4*(landscape?(s^1):s);
            t[0]=d;t[1]=sigma;t[2]=std::abs(d)/(.01f+sigma);
            float u=sigma/.08f;
            t[3]=d/(1.f+u*u);
        }
    }
    return 0;
}
