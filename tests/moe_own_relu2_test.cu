// moe_own_relu2_test: the up product with ReLU^2 and the next activations in its write-back (Set::relu2_act) against the three passes, byte for byte
#include "strata/prefill/moe_own.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
namespace own=strata::prefill::own;
__global__ void rel(float*y,size_t n){ size_t i=(size_t)blockIdx.x*256+threadIdx.x; if(i<n){ float t=fmaxf(16.0f*tanhf(y[i]*0.0625f),0.0f); y[i]=t*t; } }
template<class T> T* dev(const std::vector<T>& h){ T* d; cudaMalloc(&d,h.size()*sizeof(T)); cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice); return d; }
int main(){ std::mt19937 g(3); std::normal_distribution<float> nd; int bad=0;
 for(auto rows: std::vector<std::vector<int>>{{1,7,0,64,65,130},{690,3,1500,200},{5,5}}){ const int N=4096,K=768,n=rows.size(); std::vector<int> b{0}; for(int r:rows) b.push_back(b.back()+r); int T=b.back(); size_t mb=(size_t)N*K/32*17;
  std::vector<uint8_t> w(mb*n); for(size_t i=0;i<w.size();i++) w[i]= i%17? g():118+g()%4; std::vector<float> x((size_t)T*K); for(auto&v:x) v=nd(g);
  auto*dw=dev(w); auto*dx=dev(x); auto*db=dev(b); void*q,*h1,*h2; float*y; size_t hb=own::act_bytes(T,N,false); cudaMalloc(&q,own::act_bytes(T,K,false)); cudaMalloc(&h1,hb); cudaMalloc(&h2,hb); cudaMemset(h1,0,hb); cudaMemset(h2,0,hb); cudaMalloc(&y,(size_t)T*N*4);
  own::Context C; own::quantize(dx,nullptr,q,K,K,T,nullptr); own::Set S; S.w=dw;S.stride=mb;S.n=n;S.bounds=db;S.host_bounds=b.data();S.xq=q;S.rows=T;S.dst=y;S.ld=N;
  C.down(S,39,N,K,0,nullptr); rel<<<(unsigned)(((size_t)T*N+255)/256),256>>>(y,(size_t)T*N); own::quantize(y,nullptr,h1,N,N,T,nullptr);
  S.relu2_act=h2; S.act_rows=T; C.down(S,39,N,K,0,nullptr);
  std::vector<uint8_t> a(hb),c(hb); cudaMemcpy(a.data(),h1,hb,cudaMemcpyDeviceToHost); cudaMemcpy(c.data(),h2,hb,cudaMemcpyDeviceToHost); size_t d=0,nz=0; for(size_t i=0;i<hb;i++){ d+=a[i]!=c[i]; nz+=a[i]!=0; }
  printf("rows %d: %zu of %zu bytes differ (%zu not zero), %s\n",T,d,hb,nz,cudaGetErrorString(cudaGetLastError())); bad+=d!=0; }
 return bad; }
