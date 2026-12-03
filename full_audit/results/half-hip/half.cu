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
    unsigned value=0;switch(op){case 0: value=pack(__h2div(xv,yv));break;
case 1: value=__half_as_ushort(__habs(xh));break;
case 2: value=pack(__habs2(xv));break;
case 3: value=__half_as_ushort(__hadd(xh,yh));break;
case 4: value=pack(__hadd2(xv,yv));break;
case 5: value=pack(__hadd2_rn(xv,yv));break;
case 6: value=pack(__hadd2_sat(xv,yv));break;
case 7: value=__half_as_ushort(__hadd_rn(xh,yh));break;
case 8: value=__half_as_ushort(__hadd_sat(xh,yh));break;
case 9: value=__float_as_uint(__half2float(xh));break;
case 10: value=unsigned(int(__hbeq2(xv,yv)));break;
case 11: value=unsigned(int(__hbequ2(xv,yv)));break;
case 12: value=unsigned(int(__hbge2(xv,yv)));break;
case 13: value=unsigned(int(__hbgeu2(xv,yv)));break;
case 14: value=unsigned(int(__hbgt2(xv,yv)));break;
case 15: value=unsigned(int(__hbgtu2(xv,yv)));break;
case 16: value=unsigned(int(__hble2(xv,yv)));break;
case 17: value=unsigned(int(__hbleu2(xv,yv)));break;
case 18: value=unsigned(int(__hblt2(xv,yv)));break;
case 19: value=unsigned(int(__hbltu2(xv,yv)));break;
case 20: value=unsigned(int(__hbne2(xv,yv)));break;
case 21: value=unsigned(int(__hbneu2(xv,yv)));break;
case 22: value=__half_as_ushort(__hdiv(xh,yh));break;
case 23: value=unsigned(int(__heq(xh,yh)));break;
case 24: value=pack(__heq2(xv,yv));break;
case 25: value=unsigned(int(__hequ(xh,yh)));break;
case 26: value=pack(__hequ2(xv,yv));break;
case 27: value=__half_as_ushort(__hfma(xh,yh,zh));break;
case 28: value=pack(__hfma2(xv,yv,zv));break;
case 29: value=pack(__hfma2_sat(xv,yv,zv));break;
case 30: value=__half_as_ushort(__hfma_sat(xh,yh,zh));break;
case 31: value=unsigned(int(__hge(xh,yh)));break;
case 32: value=pack(__hge2(xv,yv));break;
case 33: value=unsigned(int(__hgeu(xh,yh)));break;
case 34: value=pack(__hgeu2(xv,yv));break;
case 35: value=unsigned(int(__hgt(xh,yh)));break;
case 36: value=pack(__hgt2(xv,yv));break;
case 37: value=unsigned(int(__hgtu(xh,yh)));break;
case 38: value=pack(__hgtu2(xv,yv));break;
case 39: value=unsigned(int(__hisinf(xh)));break;
case 40: value=unsigned(int(__hisnan(xh)));break;
case 41: value=pack(__hisnan2(xv));break;
case 42: value=unsigned(int(__hle(xh,yh)));break;
case 43: value=pack(__hle2(xv,yv));break;
case 44: value=unsigned(int(__hleu(xh,yh)));break;
case 45: value=pack(__hleu2(xv,yv));break;
case 46: value=unsigned(int(__hlt(xh,yh)));break;
case 47: value=pack(__hlt2(xv,yv));break;
case 48: value=unsigned(int(__hltu(xh,yh)));break;
case 49: value=pack(__hltu2(xv,yv));break;
case 50: value=__half_as_ushort(__hmax(xh,yh));break;
case 51: value=pack(__halves2half2(__hmax(__low2half(xv),__low2half(yv)),__hmax(__high2half(xv),__high2half(yv))));break;
case 52: value=__half_as_ushort(__hmax_nan(xh,yh));break;
case 53: value=__half_as_ushort(__hmin(xh,yh));break;
case 54: value=pack(__halves2half2(__hmin(__low2half(xv),__low2half(yv)),__hmin(__high2half(xv),__high2half(yv))));break;
case 55: value=__half_as_ushort(__hmin_nan(xh,yh));break;
case 56: value=__half_as_ushort(__hmul(xh,yh));break;
case 57: value=pack(__hmul2(xv,yv));break;
case 58: value=pack(__hmul2_rn(xv,yv));break;
case 59: value=pack(__hmul2_sat(xv,yv));break;
case 60: value=__half_as_ushort(__hmul_rn(xh,yh));break;
case 61: value=__half_as_ushort(__hmul_sat(xh,yh));break;
case 62: value=unsigned(int(__hne(xh,yh)));break;
case 63: value=pack(__hne2(xv,yv));break;
case 64: value=__half_as_ushort(__hneg(xh));break;
case 65: value=pack(__hneg2(xv));break;
case 66: value=unsigned(int(__hneu(xh,yh)));break;
case 67: value=pack(__hneu2(xv,yv));break;
case 68: value=__half_as_ushort(__hsub(xh,yh));break;
case 69: value=pack(__hsub2(xv,yv));break;
case 70: value=pack(__hsub2_rn(xv,yv));break;
case 71: value=pack(__hsub2_sat(xv,yv));break;
case 72: value=__half_as_ushort(__hsub_rn(xh,yh));break;
case 73: value=__half_as_ushort(__hsub_sat(xh,yh));break;
case 74: value=pack(h2ceil(xv));break;
case 75: value=pack(h2cos(xv));break;
case 76: value=pack(h2exp(xv));break;
case 77: value=pack(h2exp10(xv));break;
case 78: value=pack(h2exp2(xv));break;
case 79: value=pack(h2floor(xv));break;
case 80: value=pack(h2log(xv));break;
case 81: value=pack(h2log10(xv));break;
case 82: value=pack(h2log2(xv));break;
case 83: value=pack(h2rcp(xv));break;
case 84: value=pack(h2rint(xv));break;
case 85: value=pack(h2rsqrt(xv));break;
case 86: value=pack(h2sin(xv));break;
case 87: value=pack(h2sqrt(xv));break;
case 88: value=pack(h2trunc(xv));break;
case 89: value=__half_as_ushort(hceil(xh));break;
case 90: value=__half_as_ushort(hcos(xh));break;
case 91: value=__half_as_ushort(hexp(xh));break;
case 92: value=__half_as_ushort(hexp10(xh));break;
case 93: value=__half_as_ushort(hexp2(xh));break;
case 94: value=__half_as_ushort(hfloor(xh));break;
case 95: value=__half_as_ushort(hlog(xh));break;
case 96: value=__half_as_ushort(hlog10(xh));break;
case 97: value=__half_as_ushort(hlog2(xh));break;
case 98: value=__half_as_ushort(hrcp(xh));break;
case 99: value=__half_as_ushort(hrint(xh));break;
case 100: value=__half_as_ushort(hrsqrt(xh));break;
case 101: value=__half_as_ushort(hsin(xh));break;
case 102: value=__half_as_ushort(hsqrt(xh));break;
case 103: value=__half_as_ushort(htrunc(xh));break;}out[k]=value;
}
int main(int argc,char** argv){
    int devices;char pci[32];TRY(GetDeviceCount,&devices);TRY(DeviceGetPCIBusId,pci,sizeof(pci),0);
    if(argc!=2||devices!=1||strcasecmp(pci,argv[1]))return 3;
    unsigned values[]={0,1,1023,1024,5120,13312,14336,15359,15360,15361,15872,16384,16896,18688,31743,31744,32257,32768,32769,33791,33792,37888,46080,47104,48127,48128,48129,48640,49152,49664,51456,64511,64512,65025};unsigned arities[]={2,1,1,2,2,2,2,2,2,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,2,2,2,2,2,2,2,2,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1,2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};unsigned n=sizeof(values)/sizeof(*values);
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
