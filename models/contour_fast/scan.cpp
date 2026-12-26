// Exact FP32 profile reductions for the optional Windows x64 single-image path.
// Image, predicted boxes and valid-window bounds are the only inputs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>

#if defined(_WIN32)
# define PUBLIC extern "C" __declspec(dllexport)
#else
# define PUBLIC extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int W=37, A=W*W;
// NumPy uses a balanced split on contiguous buffers and eight accumulators
// inside each short block. Strided columns accumulate from top to bottom.
float pair_sum(const float *in,int n) {
    if(n<8){
        float s=-0.0f;
        for(int i=0;i<n;i++) s+=in[i];
        return s;
    }
    if(n>128){
        int left=(n/2)&~7;
        return pair_sum(in,left)+pair_sum(in+left,n-left);
    }
    float t[8];
    for(int i=0;i<8;i++) t[i]=in[i];
    int j=8;
    for(;j+8<=n;j+=8) for(int i=0;i<8;i++) t[i]+=in[j+i];
    float z=((t[0]+t[1])+(t[2]+t[3]))+((t[4]+t[5])+(t[6]+t[7]));
    for(;j<n;j++) z+=in[j];
    return z;
}

// Sampling is delegated to the very same OpenCV remap as the reference.
void coordinates(const float *box,const int32_t *win,const float *grid,float *xy,float *mask){
    float dx=box[2]-box[0],dy=box[3]-box[1];
    bool flip=std::max(dx,1.e-3f)>std::max(dy,1.e-3f);
    float w=float(win[2]-win[0]),h=float(win[3]-win[1]);
    for(int y=0;y<W;y++) for(int x=0;x<W;x++){
        int i=y*W+x;
        float sx=grid[x],sy=grid[W+y];
        float a=(box[0]+(flip?sy:sx)*dx-float(win[0]))/w;
        float b=(box[1]+(flip?sx:sy)*dy-float(win[1]))/h;
        bool valid=a>=0.f && a<=1.f && b>=0.f && b<=1.f;
        mask[i]=valid?1.f:0.f;
        xy[i*2]=a*200.f-.5f;
        xy[i*2+1]=b*200.f-.5f;
    }
}

void one(const float *pixels,const float *mask,const float *grid,float *out){
    float r[A],work[A],local[A],grad[A],ab[A];
    int n=0;
    for(int i=0;i<A;i++){
        r[i]=pixels[i];
        work[i]=r[i]*mask[i];
        n+=int(mask[i]);
    }
    float den=float(std::max(n,1)),mu=pair_sum(work,A)/den;
    for(int i=0;i<A;i++){
        float d=r[i]-mu;
        work[i]=(d*d)*mask[i];
    }
    float sd=std::sqrt(pair_sum(work,A)/den+4.f);
    for(int i=0;i<A;i++) r[i]=std::clamp((r[i]-mu)/sd,-4.f,4.f);
    for(int y=0;y<W;y++){
        int p=y*W;
        float f=pair_sum(r+p,4)*.25f,g=pair_sum(r+p+W-4,4)*.25f;
        for(int x=0;x<W;x++){
            int i=p+x;
            float t=grid[2*W+x];
            local[i]=r[i]-(1.f-t)*f-t*g;
            ab[i]=std::abs(local[i]);
            grad[i]=std::abs(x==0?r[i+1]-r[i]:x==W-1?r[i]-r[i-1]:(r[i+1]-r[i-1])*.5f);
        }
    }
    for(int axis=0;axis<2;axis++){
        int count=axis?21:25,step=axis?1:W;
        for(int q=0;q<W;q++){
            int start=axis?q*W+8:6*W+q;
            auto sum=[&](const float *z){
                if(axis) return pair_sum(z+start,count);
                float total=0;
                for(int j=0;j<count;j++) total+=z[start+j*step];
                return total;
            };
            float a=sum(r)/float(count);
            float gmax=0,amax=0,v=0;
            for(int j=0;j<count;j++){
                int i=start+j*step;
                float t=r[i]-a;
                work[j]=t*t;
                if(!axis) v+=work[j];
                gmax=std::max(gmax,grad[i]);
                amax=std::max(amax,ab[i]);
            }
            if(axis) v=pair_sum(work,count);
            float *o=out+(axis*W+q)*8;
            o[0]=a; o[1]=std::sqrt(v/float(count)); o[2]=sum(local)/float(count);
            o[3]=sum(ab)/float(count); o[4]=sum(grad)/float(count); o[5]=gmax;
            o[6]=sum(mask)/float(count); o[7]=amax;
        }
    }
}
}

PUBLIC int profile_grid(const int32_t *window,const float *boxes,int number,
                        const float *grid,float *xy,float *mask){
    if(number<0 || number>24 || window[0]>=window[2] || window[1]>=window[3]) return 1;
    for(int i=0;i<number;i++){
        for(int k=0;k<4;k++) if(!std::isfinite(boxes[4*i+k]) || std::abs(boxes[4*i+k])>1000000.f) return 2;
        coordinates(boxes+i*4,window,grid,xy+i*2*A,mask+i*A);
    }
    return 0;
}

PUBLIC int profile_rows(const float *pixels,const float *mask,int number,const float *grid,float *out){
    if(number<0 || number>8*24) return 1;
    for(int i=0;i<number;i++) one(pixels+i*A,mask+i*A,grid,out+i*2*W*8);
    return 0;
}

// Evaluate the exact numerical tree arrays in training order, including the base score.
PUBLIC int tree_rows(const float *x,int rows,int cols,const int32_t *roots,int trees,
                     const int32_t *feature,const int32_t *left,const int32_t *right,
                     const double *threshold,const double *value,int nodes,double base,double *result){
    if(rows<0 || cols<1 || trees<1 || nodes<1) return 1;
    for(int i=0;i<rows;i++){
        double z=base;
        for(int t=0;t<trees;t++){
            int k=roots[t];
            for(int depth=0;;depth++){
                if(k<0 || k>=nodes || depth>=32) return 2;
                int j=feature[k];
                if(j==-1){z+=value[k];break;}
                if(j<0 || j>=cols) return 3;
                k=(double(x[i*cols+j])<=threshold[k])?left[k]:right[k];
            }
        }
        result[i]=z;
    }
    return 0;
}
