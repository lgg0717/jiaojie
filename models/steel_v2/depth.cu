// Specialized batch-one spatial factors, 3x3 depthwise with four outputs per input.
// Input channels are contiguous. Row and column strides allow views inside CSP blocks.
// Weights are repacked once in tap, input channel, multiplier order.
__device__ inline float tofp(float v) { return v; }
__device__ inline float tofp(unsigned short v) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v));
    return f;
}
__device__ inline unsigned int pair16(float a,float b){
    unsigned int q;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(q) : "f"(b), "f"(a));
    return q;
}
__device__ inline void write4(float4 *target, int i, float4 x){target[i]=x;}
__device__ inline void write4(uint2 *target, int i, float4 x){
    target[i]=make_uint2(pair16(x.x,x.y),pair16(x.z,x.w));
}
template<class W>
__device__ inline void sum4(float4 &a, float x, W w){
    a.x=fmaf(x,tofp(w.x),a.x); a.y=fmaf(x,tofp(w.y),a.y);
    a.z=fmaf(x,tofp(w.z),a.z); a.w=fmaf(x,tofp(w.w),a.w);
}
template<class T,class W,class O,int S,int TILE>
__device__ inline void stencil(const T* __restrict__ input, const W* __restrict__ filter,
                                O* __restrict__ result, int height, int width, int channels, int sy, int sx) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    const int oh=(height+S-1)/S, ow=(width+S-1)/S, chunks=(ow+TILE-1)/TILE;
    if(tid>=oh*chunks*channels)return;
    int location=tid/channels, c=tid-location*channels, v=location/chunks;
    int u=(location-v*chunks)*TILE;
    float4 first=make_float4(0,0,0,0);
    float4 second=make_float4(0,0,0,0);
    #pragma unroll
    for(int r=0;r<3;r++){
        const int iy=v*S+r-1;
        if((unsigned int)iy>=(unsigned int)height)continue;
        const T* row=input+iy*sy+c;
        float samples[TILE+2];
        #pragma unroll
        for(int p=0;p<TILE+2;p++){
            const int ix=u*S-1+p;
            samples[p]=((unsigned int)ix<(unsigned int)width)?tofp(row[ix*sx]):0.f;
        }
        #pragma unroll
        for(int p=0;p<3;p++){
            W w=filter[(r*3+p)*channels+c];
            sum4(first,samples[p],w);
            if(TILE==2)sum4(second,samples[p+1],w);
        }
    }
    int i=(v*ow+u)*channels+c;
    write4(result,i,first);
    if(TILE==2 && u+1<ow)write4(result,i+channels,second);
}
#define ENTRY(name,T,W,O,S,L) \
extern "C" __global__ void name(const T* x,const W* w,O* y,int h,int width,int c,int sy,int sx) { \
    stencil<T,W,O,S,L>(x,w,y,h,width,c,sy,sx); }
ENTRY(f32one,float,float4,float4,1,2)
ENTRY(f32two,float,float4,float4,2,1)
ENTRY(f16one,unsigned short,ushort4,uint2,1,2)
ENTRY(f16two,unsigned short,ushort4,uint2,2,1)
