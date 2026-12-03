#ifdef AMD
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#define API(n) hip##n
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#define API(n) cuda##n
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <strings.h>
#include <vector>
#define TRY(n,...) do{auto rc=API(n)(__VA_ARGS__);if(int(rc)){std::fprintf(stderr,#n " rc=%d\n",int(rc));std::exit(2);}}while(0)
using U=unsigned long long;
__global__ void convert(const double* values,unsigned n,U* results){
    unsigned i=threadIdx.x;if(i>=n)return;double x=values[i];U input=0,output=0;
    switch(blockIdx.x){
#line 4047 "op_row"
case 0:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2bfloat16(static_cast<float>(x));auto converted=__bfloat162float(arg); input=__bfloat16_as_ushort(arg); output=__float_as_uint(converted);break;}
#line 4094 "op_row"
case 1:{auto arg=static_cast<double>(x);auto converted=__double2bfloat16(arg); input=__double_as_longlong(arg); output=__bfloat16_as_ushort(converted);break;}
#line 4095 "op_row"
case 2:{auto arg=static_cast<double>(x);auto converted=__double2float_rd(arg); input=__double_as_longlong(arg); output=__float_as_uint(converted);break;}
#line 4096 "op_row"
case 3:{auto arg=static_cast<double>(x);auto converted=__double2float_rn(arg); input=__double_as_longlong(arg); output=__float_as_uint(converted);break;}
#line 4097 "op_row"
case 4:{auto arg=static_cast<double>(x);auto converted=__double2float_ru(arg); input=__double_as_longlong(arg); output=__float_as_uint(converted);break;}
#line 4098 "op_row"
case 5:{auto arg=static_cast<double>(x);auto converted=__double2float_rz(arg); input=__double_as_longlong(arg); output=__float_as_uint(converted);break;}
#line 4101 "op_row"
case 6:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2int_rd(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4102 "op_row"
case 7:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2int_rn(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4103 "op_row"
case 8:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2int_ru(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4104 "op_row"
case 9:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2int_rz(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4105 "op_row"
case 10:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2ll_rd(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4106 "op_row"
case 11:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2ll_rn(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4107 "op_row"
case 12:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2ll_ru(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4108 "op_row"
case 13:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2ll_rz(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4110 "op_row"
case 14:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2uint_rd(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4111 "op_row"
case 15:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2uint_rn(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4112 "op_row"
case 16:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2uint_ru(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4113 "op_row"
case 17:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2uint_rz(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4114 "op_row"
case 18:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2ull_rd(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4115 "op_row"
case 19:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2ull_rn(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4116 "op_row"
case 20:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2ull_ru(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4117 "op_row"
case 21:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<double>(x);auto converted=__double2ull_rz(arg); input=__double_as_longlong(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4149 "op_row"
case 22:{auto arg=static_cast<float>(x);auto converted=__float2bfloat16(arg); input=__float_as_uint(arg); output=__bfloat16_as_ushort(converted);break;}
#line 4155 "op_row"
case 23:{auto arg=static_cast<float>(x);auto converted=__float2half(arg); input=__float_as_uint(arg); output=__half_as_ushort(converted);break;}
#line 4157 "op_row"
case 24:{auto arg=static_cast<float>(x);auto converted=__float2half_rd(arg); input=__float_as_uint(arg); output=__half_as_ushort(converted);break;}
#line 4158 "op_row"
case 25:{auto arg=static_cast<float>(x);auto converted=__float2half_rn(arg); input=__float_as_uint(arg); output=__half_as_ushort(converted);break;}
#line 4159 "op_row"
case 26:{auto arg=static_cast<float>(x);auto converted=__float2half_ru(arg); input=__float_as_uint(arg); output=__half_as_ushort(converted);break;}
#line 4160 "op_row"
case 27:{auto arg=static_cast<float>(x);auto converted=__float2half_rz(arg); input=__float_as_uint(arg); output=__half_as_ushort(converted);break;}
#line 4161 "op_row"
case 28:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2int_rd(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4162 "op_row"
case 29:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2int_rn(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4163 "op_row"
case 30:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2int_ru(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4164 "op_row"
case 31:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2int_rz(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4165 "op_row"
case 32:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2ll_rd(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4166 "op_row"
case 33:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2ll_rn(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4167 "op_row"
case 34:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2ll_ru(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4168 "op_row"
case 35:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2ll_rz(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4169 "op_row"
case 36:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2uint_rd(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4170 "op_row"
case 37:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2uint_rn(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4171 "op_row"
case 38:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2uint_ru(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4172 "op_row"
case 39:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2uint_rz(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4173 "op_row"
case 40:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2ull_rd(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4174 "op_row"
case 41:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2ull_rn(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4175 "op_row"
case 42:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2ull_ru(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4176 "op_row"
case 43:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<float>(x);auto converted=__float2ull_rz(arg); input=__float_as_uint(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4221 "op_row"
case 44:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2float(arg); input=__half_as_ushort(arg); output=__float_as_uint(converted);break;}
#line 4223 "op_row"
case 45:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2int_rd(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4224 "op_row"
case 46:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2int_rn(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4225 "op_row"
case 47:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2int_ru(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4226 "op_row"
case 48:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2int_rz(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4227 "op_row"
case 49:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2ll_rd(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4228 "op_row"
case 50:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2ll_rn(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4229 "op_row"
case 51:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2ll_ru(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4230 "op_row"
case 52:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2ll_rz(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4231 "op_row"
case 53:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2short_rd(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4232 "op_row"
case 54:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2short_rn(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4233 "op_row"
case 55:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2short_ru(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4234 "op_row"
case 56:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2short_rz(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4236 "op_row"
case 57:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2uint_rd(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4237 "op_row"
case 58:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2uint_rn(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4238 "op_row"
case 59:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2uint_ru(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4239 "op_row"
case 60:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2uint_rz(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4240 "op_row"
case 61:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2ull_rd(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4241 "op_row"
case 62:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2ull_rn(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4242 "op_row"
case 63:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2ull_ru(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4243 "op_row"
case 64:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2ull_rz(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4244 "op_row"
case 65:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2ushort_rd(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4245 "op_row"
case 66:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2ushort_rn(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4246 "op_row"
case 67:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2ushort_ru(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4247 "op_row"
case 68:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=__float2half_rn(static_cast<float>(x));auto converted=__half2ushort_rz(arg); input=__half_as_ushort(arg); output=static_cast<unsigned long long>(converted);break;}
#line 4342 "op_row"
case 69:{auto arg=static_cast<int>(x);auto converted=__int2bfloat16_rn(arg); input=static_cast<unsigned long long>(arg); output=__bfloat16_as_ushort(converted);break;}
#line 4345 "op_row"
case 70:{auto arg=static_cast<int>(x);auto converted=__int2double_rn(arg); input=static_cast<unsigned long long>(arg); output=__double_as_longlong(converted);break;}
#line 4346 "op_row"
case 71:{auto arg=static_cast<int>(x);auto converted=__int2float_rd(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4347 "op_row"
case 72:{auto arg=static_cast<int>(x);auto converted=__int2float_rn(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4348 "op_row"
case 73:{auto arg=static_cast<int>(x);auto converted=__int2float_ru(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4349 "op_row"
case 74:{auto arg=static_cast<int>(x);auto converted=__int2float_rz(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4350 "op_row"
case 75:{auto arg=static_cast<int>(x);auto converted=__int2half_rd(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4351 "op_row"
case 76:{auto arg=static_cast<int>(x);auto converted=__int2half_rn(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4352 "op_row"
case 77:{auto arg=static_cast<int>(x);auto converted=__int2half_ru(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4353 "op_row"
case 78:{auto arg=static_cast<int>(x);auto converted=__int2half_rz(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4371 "op_row"
case 79:{auto arg=static_cast<long long>(x);auto converted=__ll2double_rd(arg); input=static_cast<unsigned long long>(arg); output=__double_as_longlong(converted);break;}
#line 4372 "op_row"
case 80:{auto arg=static_cast<long long>(x);auto converted=__ll2double_rn(arg); input=static_cast<unsigned long long>(arg); output=__double_as_longlong(converted);break;}
#line 4373 "op_row"
case 81:{auto arg=static_cast<long long>(x);auto converted=__ll2double_ru(arg); input=static_cast<unsigned long long>(arg); output=__double_as_longlong(converted);break;}
#line 4374 "op_row"
case 82:{auto arg=static_cast<long long>(x);auto converted=__ll2double_rz(arg); input=static_cast<unsigned long long>(arg); output=__double_as_longlong(converted);break;}
#line 4375 "op_row"
case 83:{auto arg=static_cast<long long>(x);auto converted=__ll2float_rd(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4376 "op_row"
case 84:{auto arg=static_cast<long long>(x);auto converted=__ll2float_rn(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4377 "op_row"
case 85:{auto arg=static_cast<long long>(x);auto converted=__ll2float_ru(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4378 "op_row"
case 86:{auto arg=static_cast<long long>(x);auto converted=__ll2float_rz(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4379 "op_row"
case 87:{auto arg=static_cast<long long>(x);auto converted=__ll2half_rd(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4380 "op_row"
case 88:{auto arg=static_cast<long long>(x);auto converted=__ll2half_rn(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4381 "op_row"
case 89:{auto arg=static_cast<long long>(x);auto converted=__ll2half_ru(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4382 "op_row"
case 90:{auto arg=static_cast<long long>(x);auto converted=__ll2half_rz(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4513 "op_row"
case 91:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<short>(x);auto converted=__short2half_rd(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4514 "op_row"
case 92:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<short>(x);auto converted=__short2half_rn(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4515 "op_row"
case 93:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<short>(x);auto converted=__short2half_ru(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4516 "op_row"
case 94:{if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<short>(x);auto converted=__short2half_rz(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4542 "op_row"
case 95:{x=fabs(x);auto arg=static_cast<unsigned>(x);auto converted=__uint2double_rn(arg); input=static_cast<unsigned long long>(arg); output=__double_as_longlong(converted);break;}
#line 4543 "op_row"
case 96:{x=fabs(x);auto arg=static_cast<unsigned>(x);auto converted=__uint2float_rd(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4544 "op_row"
case 97:{x=fabs(x);auto arg=static_cast<unsigned>(x);auto converted=__uint2float_rn(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4545 "op_row"
case 98:{x=fabs(x);auto arg=static_cast<unsigned>(x);auto converted=__uint2float_ru(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4546 "op_row"
case 99:{x=fabs(x);auto arg=static_cast<unsigned>(x);auto converted=__uint2float_rz(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4547 "op_row"
case 100:{x=fabs(x);auto arg=static_cast<unsigned>(x);auto converted=__uint2half_rd(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4548 "op_row"
case 101:{x=fabs(x);auto arg=static_cast<unsigned>(x);auto converted=__uint2half_rn(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4549 "op_row"
case 102:{x=fabs(x);auto arg=static_cast<unsigned>(x);auto converted=__uint2half_ru(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4550 "op_row"
case 103:{x=fabs(x);auto arg=static_cast<unsigned>(x);auto converted=__uint2half_rz(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4556 "op_row"
case 104:{x=fabs(x);auto arg=static_cast<unsigned long long>(x);auto converted=__ull2double_rd(arg); input=static_cast<unsigned long long>(arg); output=__double_as_longlong(converted);break;}
#line 4557 "op_row"
case 105:{x=fabs(x);auto arg=static_cast<unsigned long long>(x);auto converted=__ull2double_rn(arg); input=static_cast<unsigned long long>(arg); output=__double_as_longlong(converted);break;}
#line 4558 "op_row"
case 106:{x=fabs(x);auto arg=static_cast<unsigned long long>(x);auto converted=__ull2double_ru(arg); input=static_cast<unsigned long long>(arg); output=__double_as_longlong(converted);break;}
#line 4559 "op_row"
case 107:{x=fabs(x);auto arg=static_cast<unsigned long long>(x);auto converted=__ull2double_rz(arg); input=static_cast<unsigned long long>(arg); output=__double_as_longlong(converted);break;}
#line 4560 "op_row"
case 108:{x=fabs(x);auto arg=static_cast<unsigned long long>(x);auto converted=__ull2float_rd(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4561 "op_row"
case 109:{x=fabs(x);auto arg=static_cast<unsigned long long>(x);auto converted=__ull2float_rn(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4562 "op_row"
case 110:{x=fabs(x);auto arg=static_cast<unsigned long long>(x);auto converted=__ull2float_ru(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4563 "op_row"
case 111:{x=fabs(x);auto arg=static_cast<unsigned long long>(x);auto converted=__ull2float_rz(arg); input=static_cast<unsigned long long>(arg); output=__float_as_uint(converted);break;}
#line 4564 "op_row"
case 112:{x=fabs(x);auto arg=static_cast<unsigned long long>(x);auto converted=__ull2half_rd(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4565 "op_row"
case 113:{x=fabs(x);auto arg=static_cast<unsigned long long>(x);auto converted=__ull2half_rn(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4566 "op_row"
case 114:{x=fabs(x);auto arg=static_cast<unsigned long long>(x);auto converted=__ull2half_ru(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4567 "op_row"
case 115:{x=fabs(x);auto arg=static_cast<unsigned long long>(x);auto converted=__ull2half_rz(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4577 "op_row"
case 116:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<unsigned short>(x);auto converted=__ushort2half_rd(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4578 "op_row"
case 117:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<unsigned short>(x);auto converted=__ushort2half_rn(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4579 "op_row"
case 118:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<unsigned short>(x);auto converted=__ushort2half_ru(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
#line 4580 "op_row"
case 119:{x=fabs(x);if(fabs(x)>16000.0)x=copysign(16000.0,x);auto arg=static_cast<unsigned short>(x);auto converted=__ushort2half_rz(arg); input=static_cast<unsigned long long>(arg); output=__half_as_ushort(converted);break;}
    }
    unsigned j=2*(blockIdx.x*n+i);results[j]=input;results[j+1]=output;
}
int main(int argc,char** argv){
    int devices;char pci[32];TRY(GetDeviceCount,&devices);TRY(DeviceGetPCIBusId,pci,sizeof(pci),0);
    if(argc!=3||devices!=1||strcasecmp(pci,argv[1]))return 3;
    double samples[]={-16777217.0,-32704.0,-2049.0,-3.125,-2.5,-1.9995,-1.5,-1.25,-1.0,-0.5,-0.1,-0.0,0.0,0.1,0.5,1.0,1.0000000596046448,1.00048828125,1.00390625,1.25,1.5,1.9995,2.5,3.125,2049.0,32704.0,16777217.0};unsigned n=sizeof(samples)/sizeof(double);
    U *dev;double* v;std::vector<U> data(2*120*n);
    TRY(Malloc,&dev,data.size()*sizeof(U));TRY(Malloc,&v,sizeof(samples));
    TRY(Memcpy,v,samples,sizeof(samples),API(MemcpyHostToDevice));
    convert<<<120,32>>>(v,n,dev);TRY(GetLastError);TRY(Memcpy,data.data(),dev,data.size()*sizeof(U),API(MemcpyDeviceToHost));
    TRY(Free,v);TRY(Free,dev);
    std::ofstream f(argv[2],std::ios::binary);f.write(reinterpret_cast<char*>(data.data()),data.size()*sizeof(U));f.close();if(!f)return 4;
    std::ifstream m("/proc/self/maps");std::set<std::string> paths;
    for(std::string s;std::getline(m,s);){auto i=s.find('/');if(i!=s.npos&&(s.find("libcuda")!=s.npos||s.find("libamdhip64")!=s.npos||s.find("libhsa-runtime64")!=s.npos))paths.insert(s.substr(i));}
    for(auto& s:paths)std::puts(s.c_str());
}
