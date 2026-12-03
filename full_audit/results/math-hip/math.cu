
#ifdef AMD
#include <hip/hip_runtime.h>
#define API_(n) hip##n
#else
#include <cuda_runtime.h>
#define API_(n) cuda##n
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <strings.h>
#include <vector>
#define TRY(n,...) do{auto rc=API_(n)(__VA_ARGS__);if(int(rc)){std::fprintf(stderr,#n " rc=%d\n",int(rc));std::exit(2);}}while(0)
using U=unsigned long long;
__global__ void calculate(const U* in,unsigned n,U* out) {
    unsigned j=blockIdx.y*blockDim.x+threadIdx.x;
    if(j>=n*n)return;
    const unsigned a=j/n,b=j%n,c=(a+3*b+7)%n;
    const float xf=__uint_as_float(unsigned(in[a])),yf=__uint_as_float(unsigned(in[b])),zf=__uint_as_float(unsigned(in[c]));
    const double xd=__longlong_as_double(in[n+a]),yd=__longlong_as_double(in[n+b]),zd=__longlong_as_double(in[n+c]);
    U result=0;
    switch(blockIdx.x) {
    case 0: result=__float_as_uint(__cosf(xf));break;
case 1: result=__double_as_longlong(__dadd_rn(xd,yd));break;
case 2: result=__double_as_longlong(__ddiv_rn(xd,yd));break;
case 3: result=__double_as_longlong(__dmul_rn(xd,yd));break;
case 4: result=__double_as_longlong(__drcp_rn(xd));break;
case 5: result=__double_as_longlong(__dsqrt_rn(xd));break;
case 6: result=__double_as_longlong(__dsub_rn(xd,yd));break;
case 7: result=__float_as_uint(__exp10f(xf));break;
case 8: result=__float_as_uint(__expf(xf));break;
case 9: result=__float_as_uint(__fadd_rn(xf,yf));break;
case 10: result=__float_as_uint(__fdiv_rn(xf,yf));break;
case 11: result=__float_as_uint(__fdividef(xf,yf));break;
case 12: result=__double_as_longlong(__fma_rn(xd,yd,zd));break;
case 13: result=__float_as_uint(__fmaf_rn(xf,yf,zf));break;
case 14: result=__float_as_uint(__fmul_rn(xf,yf));break;
case 15: result=__float_as_uint(__frcp_rn(xf));break;
case 16: result=__float_as_uint(__frsqrt_rn(xf));break;
case 17: result=__float_as_uint(__fsqrt_rn(xf));break;
case 18: result=__float_as_uint(__fsub_rn(xf,yf));break;
case 19: result=__float_as_uint(__log10f(xf));break;
case 20: result=__float_as_uint(__log2f(xf));break;
case 21: result=__float_as_uint(__logf(xf));break;
case 22: result=__float_as_uint(__powf(xf,yf));break;
case 23: result=__float_as_uint(__saturatef(xf));break;
case 24: result=__float_as_uint(__sinf(xf));break;
case 25: result=__float_as_uint(__tanf(xf));break;
case 26: result=__double_as_longlong(acos(xd));break;
case 27: result=__float_as_uint(acosf(xf));break;
case 28: result=__double_as_longlong(acosh(xd));break;
case 29: result=__float_as_uint(acoshf(xf));break;
case 30: result=__double_as_longlong(asin(xd));break;
case 31: result=__float_as_uint(asinf(xf));break;
case 32: result=__double_as_longlong(asinh(xd));break;
case 33: result=__float_as_uint(asinhf(xf));break;
case 34: result=__double_as_longlong(atan(xd));break;
case 35: result=__double_as_longlong(atan2(xd,yd));break;
case 36: result=__float_as_uint(atan2f(xf,yf));break;
case 37: result=__float_as_uint(atanf(xf));break;
case 38: result=__double_as_longlong(atanh(xd));break;
case 39: result=__float_as_uint(atanhf(xf));break;
case 40: result=__double_as_longlong(cbrt(xd));break;
case 41: result=__float_as_uint(cbrtf(xf));break;
case 42: result=__double_as_longlong(ceil(xd));break;
case 43: result=__float_as_uint(ceilf(xf));break;
case 44: result=__double_as_longlong(copysign(xd,yd));break;
case 45: result=__float_as_uint(copysignf(xf,yf));break;
case 46: result=__double_as_longlong(cos(xd));break;
case 47: result=__float_as_uint(cosf(xf));break;
case 48: result=__double_as_longlong(cosh(xd));break;
case 49: result=__float_as_uint(coshf(xf));break;
case 50: result=__double_as_longlong(cospi(xd));break;
case 51: result=__float_as_uint(cospif(xf));break;
case 52: result=__double_as_longlong(cyl_bessel_i0(xd));break;
case 53: result=__float_as_uint(cyl_bessel_i0f(xf));break;
case 54: result=__double_as_longlong(cyl_bessel_i1(xd));break;
case 55: result=__float_as_uint(cyl_bessel_i1f(xf));break;
case 56: result=__double_as_longlong(erf(xd));break;
case 57: result=__double_as_longlong(erfc(xd));break;
case 58: result=__float_as_uint(erfcf(xf));break;
case 59: result=__double_as_longlong(erfcinv(xd));break;
case 60: result=__float_as_uint(erfcinvf(xf));break;
case 61: result=__double_as_longlong(erfcx(xd));break;
case 62: result=__float_as_uint(erfcxf(xf));break;
case 63: result=__float_as_uint(erff(xf));break;
case 64: result=__double_as_longlong(erfinv(xd));break;
case 65: result=__float_as_uint(erfinvf(xf));break;
case 66: result=__double_as_longlong(exp(xd));break;
case 67: result=__double_as_longlong(exp10(xd));break;
case 68: result=__float_as_uint(exp10f(xf));break;
case 69: result=__double_as_longlong(exp2(xd));break;
case 70: result=__float_as_uint(exp2f(xf));break;
case 71: result=__float_as_uint(expf(xf));break;
case 72: result=__double_as_longlong(expm1(xd));break;
case 73: result=__float_as_uint(expm1f(xf));break;
case 74: result=__double_as_longlong(fabs(xd));break;
case 75: result=__float_as_uint(fabsf(xf));break;
case 76: result=__double_as_longlong(fdim(xd,yd));break;
case 77: result=__float_as_uint(fdimf(xf,yf));break;
case 78: result=__float_as_uint(fdividef(xf,yf));break;
case 79: result=__double_as_longlong(floor(xd));break;
case 80: result=__float_as_uint(floorf(xf));break;
case 81: result=__double_as_longlong(fma(xd,yd,zd));break;
case 82: result=__float_as_uint(fmaf(xf,yf,zf));break;
case 83: result=__double_as_longlong(fmax(xd,yd));break;
case 84: result=__float_as_uint(fmaxf(xf,yf));break;
case 85: result=__double_as_longlong(fmin(xd,yd));break;
case 86: result=__float_as_uint(fminf(xf,yf));break;
case 87: result=__double_as_longlong(fmod(xd,yd));break;
case 88: result=__float_as_uint(fmodf(xf,yf));break;
case 89: result=__double_as_longlong(hypot(xd,yd));break;
case 90: result=__float_as_uint(hypotf(xf,yf));break;
case 91: result=__double_as_longlong(j0(xd));break;
case 92: result=__float_as_uint(j0f(xf));break;
case 93: result=__double_as_longlong(j1(xd));break;
case 94: result=__float_as_uint(j1f(xf));break;
case 95: result=__double_as_longlong(lgamma(xd));break;
case 96: result=__float_as_uint(lgammaf(xf));break;
case 97: result=__double_as_longlong(log(xd));break;
case 98: result=__double_as_longlong(log10(xd));break;
case 99: result=__float_as_uint(log10f(xf));break;
case 100: result=__double_as_longlong(log1p(xd));break;
case 101: result=__float_as_uint(log1pf(xf));break;
case 102: result=__double_as_longlong(log2(xd));break;
case 103: result=__float_as_uint(log2f(xf));break;
case 104: result=__double_as_longlong(logb(xd));break;
case 105: result=__float_as_uint(logbf(xf));break;
case 106: result=__float_as_uint(logf(xf));break;
case 107: result=__double_as_longlong(nearbyint(xd));break;
case 108: result=__float_as_uint(nearbyintf(xf));break;
case 109: result=__double_as_longlong(nextafter(xd,yd));break;
case 110: result=__float_as_uint(nextafterf(xf,yf));break;
case 111: result=__double_as_longlong(norm3d(xd,yd,zd));break;
case 112: result=__float_as_uint(norm3df(xf,yf,zf));break;
case 113: result=__double_as_longlong(normcdf(xd));break;
case 114: result=__float_as_uint(normcdff(xf));break;
case 115: result=__double_as_longlong(normcdfinv(xd));break;
case 116: result=__float_as_uint(normcdfinvf(xf));break;
case 117: result=__double_as_longlong(pow(xd,yd));break;
case 118: result=__float_as_uint(powf(xf,yf));break;
case 119: result=__double_as_longlong(rcbrt(xd));break;
case 120: result=__float_as_uint(rcbrtf(xf));break;
case 121: result=__double_as_longlong(remainder(xd,yd));break;
case 122: result=__float_as_uint(remainderf(xf,yf));break;
case 123: result=__double_as_longlong(rhypot(xd,yd));break;
case 124: result=__float_as_uint(rhypotf(xf,yf));break;
case 125: result=__double_as_longlong(rint(xd));break;
case 126: result=__float_as_uint(rintf(xf));break;
case 127: result=__double_as_longlong(rnorm3d(xd,yd,zd));break;
case 128: result=__float_as_uint(rnorm3df(xf,yf,zf));break;
case 129: result=__double_as_longlong(round(xd));break;
case 130: result=__float_as_uint(roundf(xf));break;
case 131: result=__double_as_longlong(rsqrt(xd));break;
case 132: result=__float_as_uint(rsqrtf(xf));break;
case 133: result=__double_as_longlong(sin(xd));break;
case 134: result=__float_as_uint(sinf(xf));break;
case 135: result=__double_as_longlong(sinh(xd));break;
case 136: result=__float_as_uint(sinhf(xf));break;
case 137: result=__double_as_longlong(sinpi(xd));break;
case 138: result=__float_as_uint(sinpif(xf));break;
case 139: result=__double_as_longlong(sqrt(xd));break;
case 140: result=__float_as_uint(sqrtf(xf));break;
case 141: result=__double_as_longlong(tan(xd));break;
case 142: result=__float_as_uint(tanf(xf));break;
case 143: result=__double_as_longlong(tanh(xd));break;
case 144: result=__float_as_uint(tanhf(xf));break;
case 145: result=__double_as_longlong(tgamma(xd));break;
case 146: result=__float_as_uint(tgammaf(xf));break;
case 147: result=__double_as_longlong(trunc(xd));break;
case 148: result=__float_as_uint(truncf(xf));break;
case 149: result=__double_as_longlong(y0(xd));break;
case 150: result=__float_as_uint(y0f(xf));break;
case 151: result=__double_as_longlong(y1(xd));break;
case 152: result=__float_as_uint(y1f(xf));break;
    }
    out[blockIdx.x*n*n+j]=result;
}
int main(int argc,char** argv){
    if(argc!=3)return 2;
    char pci[32]{};int count=0;TRY(GetDeviceCount,&count);TRY(DeviceGetPCIBusId,pci,sizeof(pci),0);
    if(count!=1||strcasecmp(pci,argv[1]))return 3;
    U host[]={0x0ull,0x1ull,0x800000ull,0x33800000ull,0x3e800000ull,0x3f000000ull,0x3f7fffffull,0x3f800000ull,0x3f800001ull,0x3fc00000ull,0x40000000ull,0x40400000ull,0x41200000ull,0x7e800000ull,0x7f000000ull,0x7f7fffffull,0x7f800000ull,0x7fc00001ull,0x80000000ull,0x80000001ull,0x80800000ull,0xb3800000ull,0xbe800000ull,0xbf000000ull,0xbf7fffffull,0xbf800000ull,0xbf800001ull,0xbfc00000ull,0xc0000000ull,0xc0400000ull,0xc1200000ull,0xfe800000ull,0xff000000ull,0xff7fffffull,0xff800000ull,0xffc00001ull,0x0ull,0x1ull,0x10000000000000ull,0x3e70000000000000ull,0x3fd0000000000000ull,0x3fe0000000000000ull,0x3fefffffffffffffull,0x3ff0000000000000ull,0x3ff0000000000001ull,0x3ff8000000000000ull,0x4000000000000000ull,0x4008000000000000ull,0x4024000000000000ull,0x7fd0000000000000ull,0x7fe0000000000000ull,0x7fefffffffffffffull,0x7ff0000000000000ull,0x7ff8000000000001ull,0x8000000000000000ull,0x8000000000000001ull,0x8010000000000000ull,0xbe70000000000000ull,0xbfd0000000000000ull,0xbfe0000000000000ull,0xbfefffffffffffffull,0xbff0000000000000ull,0xbff0000000000001ull,0xbff8000000000000ull,0xc000000000000000ull,0xc008000000000000ull,0xc024000000000000ull,0xffd0000000000000ull,0xffe0000000000000ull,0xffefffffffffffffull,0xfff0000000000000ull,0xfff8000000000001ull};const unsigned n=sizeof(host)/(2*sizeof(U));
    U *in,*out;std::vector<U> data(153*n*n);
    TRY(Malloc,&in,sizeof(host));TRY(Malloc,&out,data.size()*sizeof(U));
    TRY(Memcpy,in,host,sizeof(host),API_(MemcpyHostToDevice));
    calculate<<<dim3(153,(n*n+63)/64),64>>>(in,n,out);TRY(GetLastError);
    TRY(Memcpy,data.data(),out,data.size()*sizeof(U),API_(MemcpyDeviceToHost));
    TRY(Free,out);TRY(Free,in);
    std::ofstream f(argv[2],std::ios::binary); f.write(reinterpret_cast<char*>(data.data()),data.size()*sizeof(U));f.close();if(!f)return 4;
    std::ifstream maps("/proc/self/maps");std::set<std::string> libs;
    for(std::string line;std::getline(maps,line);){auto pos=line.find('/');if(pos!=line.npos &&
        (line.find("libamdhip64")!=line.npos||line.find("libhsa-runtime64")!=line.npos||line.find("libcuda")!=line.npos))libs.insert(line.substr(pos));}
    for(const auto& lib:libs) std::puts(lib.c_str());
}
