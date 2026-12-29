#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>
namespace {
constexpr int V=202048, R=256, blocks=(V+31)/32;
__global__ void mask_neo(uint16_t* mask,int *positions,int *slots,int stride,int pos,int first,int base,unsigned rejected) {
    int row=blockIdx.y,j=blockIdx.x*256+threadIdx.x;
    int prefix=pos-first;
    bool reuse=slots && rejected && prefix+32<=stride;
    if(slots && !reuse)rejected=0;
    int start=reuse?16:0;
    if(!j){positions[row]=pos+row;if(slots)slots[row]=pos-base+row+start;}
    if(j>=stride)return;
    int d=j-prefix;
    bool visible=d<0 ? d>row-2048 : slots && d>=start && d<start+16;
    bool old=d>=0 && d<16 && ((rejected>>d)&1U);
    mask[row*stride+j]=visible?0:old?(slots?0xc100:0xbe00):0xfc00;
}
struct Hit{float val;int id;};
__device__ Hit best(Hit a,Hit b){return b.val>a.val || (b.val==a.val && b.id<a.id)?b:a;}
using bf=__nv_bfloat16;
__global__ void score(const bf* pred,const bf* succ,const float *gate,const float *raw,
                      int anchor,int step,const int *prev,Hit *out){
    // One warp per vocabulary row. Each block scores 32 rows.
    __shared__ float x[R];
    __shared__ Hit maxima[8];
    int t=threadIdx.x,w=t/32,l=t%32;
    int p=step?prev[step-1]:anchor;
    x[t]=__bfloat162float(pred[p*R+t])*gate[step*R+t];
    __syncthreads();
    Hit h={-INFINITY,0};
    #pragma unroll
    for(int j=0;j<4;j++){
        int id=blockIdx.x*32+8*j+w;
        auto data=reinterpret_cast<const uint4*>(succ+id*R)[l];
        auto a=reinterpret_cast<const bf*>(&data);
        float y=0;
        #pragma unroll
        for(int k=0;k<8;k++)y=fmaf(__bfloat162float(a[k]),x[8*l+k],y);
        for(int off=16;off;off/=2)y+=__shfl_down_sync(~0u,y,off);
        if(l==0)h=best(h,{y+raw[V*step+id],id});
    }
    if(!l)maxima[w]=h;
    __syncthreads();
    if(!t){for(int i=1;i<8;i++)h=best(h,maxima[i]);out[blockIdx.x]=h;}
}
__global__ void pick(const Hit* out,int* dst){
    __shared__ Hit h[256];int t=threadIdx.x;
    Hit a={-INFINITY,0};
    for(int i=t;i<blocks;i+=256)a=best(a,out[i]);
    h[t]=a;
    for(int j=128;j;j>>=1){__syncthreads();if(t<j)h[t]=best(h[t],h[t+j]);}
    if(!t)*dst=h[0].id;
}
}
extern "C" void neo_mask(void *dst,void *positions,void *slots,int stride,int pos,int first,int base,unsigned rejected){
    if(!dst||!positions||pos<first||first<base||stride<pos-first+16)throw std::runtime_error("DNeo window");
    mask_neo<<<dim3((stride+255)/256,16),256>>>((uint16_t*)dst,(int*)positions,(int*)slots,stride,pos,first,base,rejected);
    if(cudaGetLastError()!=cudaSuccess||cudaStreamSynchronize(nullptr)!=cudaSuccess)throw std::runtime_error("neo mask launch failed");
}
extern "C" void neo_choose(void *p,void *s,void *g,void *z,int root,int n,uint32_t *out){
    static Hit* scratch=nullptr;
    if(!scratch && cudaMalloc(&scratch,blocks*sizeof(Hit)+16*sizeof(int))!=cudaSuccess)throw std::runtime_error("neo workspace");
    int *ids=(int*)(scratch+blocks);
    for(int i=0;i<n;i++){
        score<<<blocks,256>>>((bf*)p,(bf*)s,(float*)g,(float*)z,root,i,ids,scratch);
        pick<<<1,256>>>(scratch,ids+i);
    }
    if(cudaMemcpy(out,ids,n*4,cudaMemcpyDeviceToHost)!=cudaSuccess)throw std::runtime_error("neo choose failed");
}
