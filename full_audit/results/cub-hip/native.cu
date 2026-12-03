#if defined(AMD)
#include <hipcub/hipcub.hpp>
#else
#include <cub/cub.cuh>
#endif
#ifdef AMD
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define API(n) hip##n
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define API(n) cuda##n
#endif
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <strings.h>
#include <vector>
#define TRY(n,...) do{auto rc=API(n)(__VA_ARGS__);if(int(rc)){std::fprintf(stderr,#n " rc=%d\n",int(rc));std::exit(2);}}while(0)
__device__ unsigned pack(__half2 v) {
    return unsigned(__half_as_ushort(__low2half(v))) | (unsigned(__half_as_ushort(__high2half(v)))<<16);
}
__device__ __half2 pair(unsigned s) {return __halves2half2(__ushort_as_half(s),__ushort_as_half(s^0x8000u));}
__global__ void half_math(unsigned op,unsigned arity,const unsigned* samples,unsigned n,unsigned count,unsigned* out) {
    unsigned k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=count)return;
    unsigned a=arity==1?k:samples[k/n],b=arity==1?0:samples[k%n],c=arity==1?0:samples[(k/n+3*(k%n)+7)%n];
    __half xh=__ushort_as_half(a),yh=__ushort_as_half(b),zh=__ushort_as_half(c);
    __half2 xv=pair(a),yv=pair(b),zv=pair(c);
    unsigned value=0;switch(op){
case 0:
#ifdef CUB_MAX
 value=unsigned(1);
#else
 value=0xffffffffu;
#endif
 break;
case 1:
#ifdef CUB_MIN
 value=unsigned(1);
#else
 value=0xffffffffu;
#endif
 break;
case 2:
#ifdef BEGIN_HIPCUB_NAMESPACE
 value=unsigned(1);
#else
 value=0xffffffffu;
#endif
 break;
case 3:
#ifdef END_HIPCUB_NAMESPACE
 value=unsigned(1);
#else
 value=0xffffffffu;
#endif
 break;
case 4:
#ifdef HIPCUB_ARCH
 value=unsigned(HIPCUB_ARCH);
#else
 value=0xffffffffu;
#endif
 break;
case 5:
#ifdef HIPCUB_WARP_THREADS
 value=unsigned(HIPCUB_WARP_THREADS);
#else
 value=0xffffffffu;
#endif
 break;
case 6:
#ifdef HIPCUB_RUNTIME_FUNCTION
 value=unsigned(1);
#else
 value=0xffffffffu;
#endif
 break;
case 7:
#ifdef HIPCUB_STDERR
 value=unsigned(1);
#else
 value=0xffffffffu;
#endif
 break;
case 8:
#ifdef HipcubDebug
 value=unsigned(1);
#else
 value=0xffffffffu;
#endif
 break;
case 9:
#ifdef _HipcubLog
 value=unsigned(1);
#else
 value=0xffffffffu;
#endif
 break;
case 10:
#ifdef __HIPCUB_ALIGN_BYTES
 value=unsigned(1);
#else
 value=0xffffffffu;
#endif
 break;
}out[k]=value;
}
int main(int argc,char** argv){
    int devices;char pci[32];TRY(GetDeviceCount,&devices);TRY(DeviceGetPCIBusId,pci,sizeof(pci),0);
    if(argc!=2||devices!=1||strcasecmp(pci,argv[1]))return 3;
    unsigned values[]={0};unsigned arities[]={2,2,2,2,2,2,2,2,2,2,2};unsigned n=sizeof(values)/sizeof(*values);
    unsigned *in,*out;TRY(Malloc,&in,sizeof(values));TRY(Malloc,&out,65536*sizeof(unsigned));
    TRY(Memcpy,in,values,sizeof(values),API(MemcpyHostToDevice));std::vector<unsigned> cpu(65536);
    for(unsigned op=0;op<sizeof(arities)/sizeof(*arities);++op){
        unsigned count=arities[op]==1?65536:n*n;
        half_math<<<(count+127)/128,128>>>(op,arities[op],in,n,count,out);TRY(GetLastError);
        TRY(Memcpy,cpu.data(),out,count*sizeof(unsigned),API(MemcpyDeviceToHost));
        if(std::fwrite(cpu.data(),sizeof(unsigned),count,stdout)!=count)return 4;
    }
    TRY(Free,in);TRY(Free,out);
    std::ifstream maps("/proc/self/maps"); std::set<std::string> paths;
    for(std::string s;std::getline(maps,s);){auto j=s.find('/');if(j!=s.npos&&(s.find("libamdhip64")!=s.npos||s.find("libhsa-runtime64")!=s.npos||s.find("libcuda")!=s.npos)) paths.insert(s.substr(j));}
    for(auto& s:paths)std::fprintf(stderr,"%s\n",s.c_str());
}
