#ifdef AMD
#include <hip/hip_runtime.h>
#include <hip/hip_complex.h>
#define API(n) hip##n
#define D(a,b) make_hipDoubleComplex(a,b)
#define F(a,b) make_hipFloatComplex(a,b)
#else
#include <cuda_runtime.h>
#include <cuComplex.h>
#define API(n) cuda##n
#define D(a,b) make_cuDoubleComplex(a,b)
#define F(a,b) make_cuFloatComplex(a,b)
#endif
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <strings.h>
#include <vector>
using U = unsigned long long;
#define TRY(n,...) do { if (auto rc=API(n)(__VA_ARGS__)) { std::fprintf(stderr,#n " rc=%d\n",int(rc)); std::exit(2); } } while(0)
__device__ U bits(float x) { return __float_as_uint(x); }
__device__ U bits(double x) { return (U)__double_as_longlong(x); }
__global__ void evaluate(const double* samples, unsigned n, U* result) {
    unsigned op=blockIdx.y, k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=n*n) return;
    unsigned x=k/n, y=k%n, z=(x+3*y+7)%n;
    auto xd=D(samples[2*x],samples[2*x+1]), yd=D(samples[2*y],samples[2*y+1]), zd=D(samples[2*z],samples[2*z+1]);
    auto xf=F(float(xd.x),float(xd.y)), yf=F(float(yd.x),float(yd.y)), zf=F(float(zd.x),float(zd.y));
    U u=0,v=0;
    switch(op) {
case 0: {auto t=hipCabs(xd);u=bits(t);break;}
case 1: {auto t=hipCabsf(xf);u=bits(t);break;}
case 2: {auto t=hipCadd(xd,yd);u=bits(t.x);v=bits(t.y);break;}
case 3: {auto t=hipCaddf(xf,yf);u=bits(t.x);v=bits(t.y);break;}
case 4: {auto t=hipCdiv(xd,yd);u=bits(t.x);v=bits(t.y);break;}
case 5: {auto t=hipCdivf(xf,yf);u=bits(t.x);v=bits(t.y);break;}
case 6: {auto t=hipCfma(xd,yd,zd);u=bits(t.x);v=bits(t.y);break;}
case 7: {auto t=hipCfmaf(xf,yf,zf);u=bits(t.x);v=bits(t.y);break;}
case 8: {auto t=hipCimag(xd);u=bits(t);break;}
case 9: {auto t=hipCimagf(xf);u=bits(t);break;}
case 10: {auto t=hipCmul(xd,yd);u=bits(t.x);v=bits(t.y);break;}
case 11: {auto t=hipCmulf(xf,yf);u=bits(t.x);v=bits(t.y);break;}
case 12: {auto t=hipComplexDoubleToFloat(xd);u=bits(t.x);v=bits(t.y);break;}
case 13: {auto t=hipComplexFloatToDouble(xf);u=bits(t.x);v=bits(t.y);break;}
case 14: {auto t=hipConj(xd);u=bits(t.x);v=bits(t.y);break;}
case 15: {auto t=hipConjf(xf);u=bits(t.x);v=bits(t.y);break;}
case 16: {auto t=hipCreal(xd);u=bits(t);break;}
case 17: {auto t=hipCrealf(xf);u=bits(t);break;}
case 18: {auto t=hipCsub(xd,yd);u=bits(t.x);v=bits(t.y);break;}
case 19: {auto t=hipCsubf(xf,yf);u=bits(t.x);v=bits(t.y);break;}
case 20: {auto t=make_hipComplex(xf.x,xf.y);u=bits(t.x);v=bits(t.y);break;}
case 21: {auto t=make_hipDoubleComplex(xd.x,xd.y);u=bits(t.x);v=bits(t.y);break;}
case 22: {auto t=make_hipFloatComplex(xf.x,xf.y);u=bits(t.x);v=bits(t.y);break;}
    }
    unsigned p=2*(op*n*n+k);result[p]=u;result[p+1]=v;
}
int main(int argc,char** argv) {
    char pci[32];int count;
    TRY(GetDeviceCount,&count);TRY(DeviceGetPCIBusId,pci,sizeof(pci),0);
    if (argc!=3 || count!=1 || strcasecmp(argv[1],pci)) return 3;
    U input[]={0x0ull,0x0ull,0x8000000000000000ull,0x0ull,0x0ull,0x8000000000000000ull,0x3ff0000000000000ull,0x4000000000000000ull,0xc008000000000000ull,0x4010000000000000ull,0x4630000000000000ull,0x4620000000000000ull,0x39b0000000000000ull,0xb9a0000000000000ull,0x7830000000000000ull,0x7820000000000000ull,0x7b0000000000000ull,0x7a0000000000000ull,0x3ff0000020000000ull,0xbff0000000000000ull,0x7ff0000000000000ull,0x4000000000000000ull,0xfff0000000000000ull,0x7ff0000000000000ull,0x7ff8000000000000ull,0x4000000000000000ull,0xbff0000000000000ull,0x7ff8000000000000ull};unsigned n=sizeof(input)/(2*sizeof(U));
    U *out;double *samples;std::vector<U> result(2*23*n*n);
    TRY(Malloc,&samples,sizeof(input));TRY(Malloc,&out,result.size()*sizeof(U));
    TRY(Memcpy,samples,input,sizeof(input),API(MemcpyHostToDevice));
    evaluate<<<dim3((n*n+63)/64,23),64>>>(samples,n,out);TRY(GetLastError);
    TRY(Memcpy,result.data(),out,result.size()*sizeof(U),API(MemcpyDeviceToHost));
    TRY(Free,out);TRY(Free,samples);
    std::ofstream f(argv[2],std::ios::binary);f.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(U));f.close();if (!f) return 4;
    std::ifstream maps("/proc/self/maps");std::set<std::string> paths;
    for(std::string line;std::getline(maps,line);){auto j=line.find('/');if(j!=line.npos&&(line.find("libamdhip64")!=line.npos||line.find("libhsa-runtime64")!=line.npos||line.find("libcuda")!=line.npos))paths.insert(line.substr(j));}
    for(auto& p:paths)std::puts(p.c_str());
}
