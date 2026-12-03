// New independent API cases. Reuse device identity / allocation helpers only.
#define main initial_lab_entry_not_used
#include "memop_lab.cpp"
#undef main
#include <cmath>
#include <limits>

static int memset_offset(unsigned offset, bool async) {
  void* allocation = nullptr;
  CHECK(api::Malloc(&allocation, 8192));
  auto* dst = static_cast<unsigned char*>(allocation)+offset;
  api::Stream stream = nullptr;
  for (unsigned repeat = 0; repeat < 3; ++repeat) {
    CHECK(api::DeviceSynchronize());
    bounded_delay<<<1,1>>>(1000); CHECK(api::GetLastError());
    CHECK(api::DeviceSynchronize());
    bounded_delay<<<1,1>>>(static_cast<unsigned long long>(device_clock_khz)*30);
    CHECK(api::GetLastError());
    const auto start=Clock::now();
#if defined(LAB_HIP)
    const auto rc=async ? hipMemsetAsync(dst,0xab,4096,stream) : hipMemset(dst,0xab,4096);
#else
    const auto rc=async ? cudaMemsetAsync(dst,0xab,4096,stream) : cudaMemset(dst,0xab,4096);
#endif
    const double elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    CHECK(rc);
    const auto query=api::StreamQuery(stream);
    CHECK(api::DeviceSynchronize());
    std::vector<unsigned char> actual(4096);
    CHECK(api::Memcpy(actual.data(),dst,actual.size(),api::d2h));
    const auto bad=std::count_if(actual.begin(),actual.end(),[](auto x){return x!=0xab;});
    std::printf("RESULT {\"case\":\"D09\",\"offset\":%u,\"async_api\":%s,\"repeat\":%u,\"api_host_us\":%.3f,\"stream_complete_at_return\":%s,\"query_code\":%d,\"bad_bytes\":%zu}\n",
      offset,async?"true":"false",repeat,elapsed,query==api::success?"true":"false",int(query),size_t(bad));
    if(bad)return 1;
  }
  CHECK(api::Free(allocation));return 0;
}

static int destroy_stream() {
  api::Stream stream=nullptr;CHECK(api::StreamCreateWithFlags(&stream,api::nonblocking));
  api::Event done=nullptr;CHECK(api::EventCreateWithFlags(&done,api::disable_timing));
  unsigned* device=nullptr;CHECK(api::Malloc(reinterpret_cast<void**>(&device),64*sizeof(unsigned)));
  bounded_delay<<<1,1,0,stream>>>(1000);CHECK(api::GetLastError());
  fill_data<<<1,64,0,stream>>>(device,64,1);CHECK(api::GetLastError());
  CHECK(api::StreamSynchronize(stream));
  bounded_delay<<<1,1,0,stream>>>(static_cast<unsigned long long>(device_clock_khz)*30);
  fill_data<<<1,64,0,stream>>>(device,64,33);CHECK(api::GetLastError());
  CHECK(api::EventRecord(done,stream));
  const auto start=Clock::now();CHECK(api::StreamDestroy(stream));
  const auto elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
#if defined(LAB_HIP)
  const auto query=hipEventQuery(done);
#else
  const auto query=cudaEventQuery(done);
#endif
  CHECK(api::EventSynchronize(done));
  std::vector<unsigned> values(64);CHECK(api::Memcpy(values.data(),device,256,api::d2h));
  unsigned bad=0;for(unsigned i=0;i<64;++i)bad+=values[i]!=pattern(33,i);
  std::printf("RESULT {\"case\":\"D10\",\"api_host_us\":%.3f,\"event_complete_after_destroy\":%s,\"query_code\":%d,\"bad_words\":%u}\n",
    elapsed,query==api::success?"true":"false",int(query),bad);
  CHECK(api::EventDestroy(done));CHECK(api::Free(device));return bad?1:0;
}

static int free_probe(const std::string& origin) {
  api::Stream stream=nullptr;CHECK(api::StreamCreateWithFlags(&stream,api::nonblocking));
  void* victim=nullptr;
  if(origin=="async") {
#if defined(LAB_HIP)
    CHECK(hipMallocAsync(&victim,4096,stream));
#else
    CHECK(cudaMallocAsync(&victim,4096,stream));
#endif
    CHECK(api::StreamSynchronize(stream));
  } else if(origin=="normal") CHECK(api::Malloc(&victim,4096));
  unsigned* output=nullptr;CHECK(api::Malloc(reinterpret_cast<void**>(&output),64*sizeof(unsigned)));
  bounded_delay<<<1,1,0,stream>>>(1000);fill_data<<<1,64,0,stream>>>(output,64,1);
  CHECK(api::GetLastError());CHECK(api::StreamSynchronize(stream));
  bounded_delay<<<1,1,0,stream>>>(static_cast<unsigned long long>(device_clock_khz)*30);
  fill_data<<<1,64,0,stream>>>(output,64,44);CHECK(api::GetLastError());
  const auto begin=Clock::now();const auto rc=api::Free(victim);
  const auto elapsed=std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
  const auto query=api::StreamQuery(stream);
  CHECK(api::StreamSynchronize(stream));
  std::vector<unsigned> values(64);CHECK(api::Memcpy(values.data(),output,256,api::d2h));
  unsigned bad=0;for(unsigned i=0;i<64;++i)bad+=values[i]!=pattern(44,i);
  std::printf("RESULT {\"case\":\"D11\",\"allocation_origin\":\"%s\",\"free_code\":%d,\"api_host_us\":%.3f,\"stream_complete_at_return\":%s,\"bad_words\":%u,\"victim_used_by_pending_work\":false}\n",
    origin.c_str(),int(rc),elapsed,query==api::success?"true":"false",bad);
  CHECK(api::Free(output));CHECK(api::StreamDestroy(stream));return bad||rc!=api::success?1:0;
}

static int limits_probe() {
#if defined(LAB_HIP)
  const hipLimit_t limits[]={hipLimitStackSize,hipLimitPrintfFifoSize,hipLimitMallocHeapSize};
#else
  const cudaLimit limits[]={cudaLimitStackSize,cudaLimitPrintfFifoSize,cudaLimitMallocHeapSize};
#endif
  const char* labels[]={"stack","printf_fifo","device_malloc_heap"};
  for(unsigned i=0;i<3;++i){
    size_t value=0,after=0;
#if defined(LAB_HIP)
    auto get=hipDeviceGetLimit(&value,limits[i]);
    auto set=get==api::success?hipDeviceSetLimit(limits[i],value):get;
    auto get_after=hipDeviceGetLimit(&after,limits[i]);
#else
    auto get=cudaDeviceGetLimit(&value,limits[i]);
    auto set=get==api::success?cudaDeviceSetLimit(limits[i],value):get;
    auto get_after=cudaDeviceGetLimit(&after,limits[i]);
#endif
    std::printf("RESULT {\"case\":\"D12\",\"limit\":\"%s\",\"get_code\":%d,\"get_text\":\"%s\",\"bytes_before\":%zu,\"set_attempted\":%s,\"set_code\":%d,\"get_after_code\":%d,\"bytes_after\":%zu}\n",
      labels[i],int(get),api::error(get),value,get==api::success?"true":"false",int(set),int(get_after),after);
  }return 0;
}

static int pointer_probe() {
  HostBuffer ordinary(4096,false,true),pinned(4096);
  void* device=nullptr;CHECK(api::Malloc(&device,4096));
  const void* pointers[]={nullptr,ordinary.host,pinned.host,device,static_cast<char*>(device)+16};
  const char* labels[]={"null","unregistered_host","mapped_pinned_host","device_base","device_offset16"};
  for(unsigned i=0;i<5;++i){
#if defined(LAB_HIP)
    hipPointerAttribute_t attributes{};auto rc=hipPointerGetAttributes(&attributes,pointers[i]);
#else
    cudaPointerAttributes attributes{};auto rc=cudaPointerGetAttributes(&attributes,pointers[i]);
#endif
    std::printf("RESULT {\"case\":\"D13\",\"memory\":\"%s\",\"query_code\":%d,\"type_numeric\":%d,\"host_alias_equals_input\":%s,\"device_alias_equals_input\":%s,\"alias_fields_not_a_contract_for_unregistered\":true}\n",
      labels[i],int(rc),int(attributes.type),attributes.hostPointer==pointers[i]?"true":"false",attributes.devicePointer==pointers[i]?"true":"false");
    (void)api::GetLastError();
  }
  CHECK(api::Free(device));return 0;
}

__global__ void dynamic_shared_probe(unsigned* output,unsigned size) {
  extern __shared__ unsigned char scratch[];
  if(threadIdx.x==0){scratch[0]=17;scratch[size-1]=29;output[0]=scratch[0]+scratch[size-1];}
}

static int shared_probe() {
  api::Attributes before{},after{};auto fn=reinterpret_cast<const void*>(dynamic_shared_probe);
  CHECK(api::FuncGetAttributes(&before,fn));
#if defined(LAB_HIP)
  auto set=hipFuncSetAttribute(fn,hipFuncAttributeMaxDynamicSharedMemorySize,1024);
#else
  auto set=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,1024);
#endif
  CHECK(api::FuncGetAttributes(&after,fn));
  std::printf("RESULT {\"case\":\"D14\",\"kind\":\"attribute\",\"requested_max_bytes\":1024,\"before_max_bytes\":%d,\"set_code\":%d,\"after_max_bytes\":%d}\n",before.maxDynamicSharedSizeBytes,int(set),after.maxDynamicSharedSizeBytes);
  unsigned* output=nullptr;CHECK(api::Malloc(reinterpret_cast<void**>(&output),sizeof(unsigned)));
  for(unsigned size:{512u,2048u}){
    dynamic_shared_probe<<<1,32,size>>>(output,size);
    const auto launch=api::GetLastError();
    int sync=-1;unsigned result=0;
    if(launch==api::success){const auto rc=api::DeviceSynchronize();sync=int(rc);if(rc==api::success)CHECK(api::Memcpy(&result,output,4,api::d2h));}
    std::printf("RESULT {\"case\":\"D14\",\"kind\":\"launch\",\"shared_bytes\":%u,\"launch_code\":%d,\"launch_text\":\"%s\",\"sync_code\":%d,\"value\":%u,\"expected_when_executed\":46}\n",size,int(launch),api::error(launch),sync,result);
  }
  CHECK(api::Free(output));return 0;
}

static int priority_probe() {
  int least=123456,greatest=123456;
#if defined(LAB_HIP)
  CHECK(hipDeviceGetStreamPriorityRange(&least,&greatest));
#else
  CHECK(cudaDeviceGetStreamPriorityRange(&least,&greatest));
#endif
  for(int requested:{greatest-1,greatest,0,least,least+1}){
    api::Stream stream=nullptr;int actual=123456;
#if defined(LAB_HIP)
    auto create=hipStreamCreateWithPriority(&stream,api::nonblocking,requested);
    auto query=create==api::success?hipStreamGetPriority(stream,&actual):create;
#else
    auto create=cudaStreamCreateWithPriority(&stream,api::nonblocking,requested);
    auto query=create==api::success?cudaStreamGetPriority(stream,&actual):create;
#endif
    std::printf("RESULT {\"case\":\"D15\",\"least\":%d,\"greatest\":%d,\"requested\":%d,\"create_code\":%d,\"query_code\":%d,\"actual\":%d}\n",least,greatest,requested,int(create),int(query),actual);
    if(create==api::success)CHECK(api::StreamDestroy(stream));
  }return 0;
}

__global__ void fast_divide(const float* x,const float* y,unsigned* fast,unsigned* ordinary){
  unsigned i=threadIdx.x;fast[i]=__float_as_uint(__fdividef(x[i],y[i]));ordinary[i]=__float_as_uint(x[i]/y[i]);
}
static int math_probe() {
  const float huge=std::ldexp(1.0f,127);
  const float x[]={1.f,huge,1.f,std::numeric_limits<float>::infinity()};
  const float y[]={3.f,huge,huge,huge};
  float *dx=nullptr,*dy=nullptr;unsigned *df=nullptr,*dr=nullptr;
  CHECK(api::Malloc(reinterpret_cast<void**>(&dx),sizeof(x)));CHECK(api::Malloc(reinterpret_cast<void**>(&dy),sizeof(y)));
  CHECK(api::Malloc(reinterpret_cast<void**>(&df),16));CHECK(api::Malloc(reinterpret_cast<void**>(&dr),16));
  CHECK(api::Memcpy(dx,x,sizeof(x),api::h2d));CHECK(api::Memcpy(dy,y,sizeof(y),api::h2d));
  fast_divide<<<1,4>>>(dx,dy,df,dr);CHECK(api::GetLastError());
  unsigned fast[4],ordinary[4];CHECK(api::Memcpy(fast,df,16,api::d2h));CHECK(api::Memcpy(ordinary,dr,16,api::d2h));
  const char* labels[]={"one_over_three","huge_over_huge","one_over_huge","infinity_over_huge"};
  for(unsigned i=0;i<4;++i){unsigned xb,yb;std::memcpy(&xb,x+i,4);std::memcpy(&yb,y+i,4);
    std::printf("RESULT {\"case\":\"D16\",\"input\":\"%s\",\"x_bits\":%u,\"y_bits\":%u,\"fast_result_bits\":%u,\"ordinary_result_bits\":%u}\n",labels[i],xb,yb,fast[i],ordinary[i]);}
  CHECK(api::Free(dx));CHECK(api::Free(dy));CHECK(api::Free(df));CHECK(api::Free(dr));return 0;
}

int main(int argc,char** argv){
  std::setvbuf(stdout,nullptr,_IOLBF,0);if(argc<2)return 2;identity();std::string command=argv[1];int rc=2;
  if(command=="identity")rc=0;
  else if(command=="memset"&&argc==4)rc=memset_offset(std::stoul(argv[2]),std::string(argv[3])=="async");
  else if(command=="destroy")rc=destroy_stream();
  else if(command=="free"&&argc==3)rc=free_probe(argv[2]);
  else if(command=="limits")rc=limits_probe();
  else if(command=="pointer")rc=pointer_probe();
  else if(command=="shared")rc=shared_probe();
  else if(command=="priority")rc=priority_probe();
  else if(command=="math")rc=math_probe();
  dump_dsos();return rc;
}
