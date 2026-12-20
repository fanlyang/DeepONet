#pragma once
#include "structured_mapping.h"
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <onnxruntime_cxx_api.h>
#include <array>
#include <random>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <chrono>

namespace native_c9 {
class LearnedOperator {
  dealii::SparsityPattern pattern;
public:
  dealii::SparseMatrix<double> B;
  size_t memory_consumption() const { return B.memory_consumption()+pattern.memory_consumption(); }
  void build_and_verify(const dealii::SparseMatrix<double>& A,const Grid& g,const char* path) {
    constexpr int H=36,C=32,K=1089;
    const auto n=A.m();
    AssertThrow(n==g.M.size() && A.n()==n,dealii::ExcMessage("Matrix/grid mismatch"));
    std::vector<double> dinv(n);
    std::vector<std::array<float,9>> features(n);
    dealii::DynamicSparsityPattern dsp(n,n);
    for(Index i=0;i<n;++i) {
      double d=A.diag_element(i);
      AssertThrow(std::isfinite(d)&&d>0,dealii::ExcMessage("Invalid diagonal"));
      dinv[i]=1/d; features[i][0]=1;
      int c=1;
      for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx)
        if(dy||dx) features[i][c++]=static_cast<float>(A.el(i,g.at(g.gy[i]+dy,g.gx[i]+dx))/d);
      for(auto e=A.begin(i);e!=A.end(i);++e) if(e->value()!=0) {
        auto j=e->column(); int dx=std::abs(g.gx[i]-g.gx[j]),dy=std::abs(g.gy[i]-g.gy[j]);
        int s=g.side;
        AssertThrow(std::min(dx,s-dx)<=1 && std::min(dy,s-dy)<=1,dealii::ExcMessage("Nonlocal FEM stencil"));
      }
      for(int dy=-2;dy<=2;++dy) for(int dx=-2;dx<=2;++dx) dsp.add(i,g.at(g.gy[i]+dy,g.gx[i]+dx));
    }
    B.clear(); pattern.copy_from(dsp); B.reinit(pattern);
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING,"native-C9");
    Ort::SessionOptions opts; opts.SetIntraOpNumThreads(1); opts.SetInterOpNumThreads(1);
    Ort::Session session(env,path,opts);
    auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    std::vector<float> r(H*H),T(C*C*K),S(9*H*H);
    std::array<int64_t,3> rs{{1,H,H}},ss{{9,H,H}}; std::array<int64_t,2> ts{{C*C,K}};
    auto infer=[&]() {
      std::vector<Ort::Value> in;
      in.emplace_back(Ort::Value::CreateTensor<float>(mem,r.data(),r.size(),rs.data(),rs.size()));
      in.emplace_back(Ort::Value::CreateTensor<float>(mem,T.data(),T.size(),ts.data(),ts.size()));
      in.emplace_back(Ort::Value::CreateTensor<float>(mem,S.data(),S.size(),ss.data(),ss.size()));
      const char* names[]={"residual","trunk","stencil"}; const char* out[]={"correction"};
      auto y=session.Run(Ort::RunOptions{nullptr},names,in.data(),in.size(),out,1);
      AssertThrow(y[0].GetTensorTypeAndShapeInfo().GetElementCount()==C*C,dealii::ExcMessage("Unexpected output size"));
      const float* p=y[0].GetTensorData<float>(); return std::vector<float>(p,p+C*C);
    };
    std::mt19937 gen(42); std::normal_distribution<double> normal;
    dealii::Vector<double> residual(n),reference(n),actual(n);
    for(Index i=0;i<n;++i) residual[i]=normal(gen);
    unsigned int patches=0;
    auto start=std::chrono::steady_clock::now();
    for(int py=0;py<int(g.side);py+=C) for(int px=0;px<int(g.side);px+=C) {
      ++patches;
      for(int y=0;y<H;++y) for(int x=0;x<H;++x) {
        auto j=g.at(py+y-2,px+x-2);
        for(int c=0;c<9;++c) S[c*H*H+y*H+x]=features[j][c];
      }
      for(int y=0;y<C;++y) for(int x=0;x<C;++x) {
        auto i=g.at(py+y,px+x); size_t k=(y*C+x)*K; T[k++]=1;
        for(int a=-16;a<=16;++a) for(int b=-16;b<=16;++b) if(a>0||(a==0&&b>0)) {
          double phase=a*g.xi[i]+b*g.eta[i]; T[k++]=std::cos(phase); T[k++]=std::sin(phase);
        }
      }
      for(int cy=0;cy<5;++cy) for(int cx=0;cx<5;++cx) {
        for(int y=0;y<H;++y) for(int x=0;x<H;++x) r[y*H+x]=(y%5==cy&&x%5==cx)?1.f:0.f;
        auto out=infer();
        for(int y=0;y<C;++y) for(int x=0;x<C;++x) {
          int hy=y+(cy-y%5+5)%5, hx=x+(cx-x%5+5)%5;
          auto i=g.at(py+y,px+x),j=g.at(py+hy-2,px+hx-2);
          AssertThrow(std::isfinite(out[y*C+x]),dealii::ExcMessage("Nonfinite ONNX coefficient"));
          B.set(i,j,double(out[y*C+x])*dinv[j]);
        }
      }
      for(int y=0;y<H;++y) for(int x=0;x<H;++x) {auto j=g.at(py+y-2,px+x-2); r[y*H+x]=residual[j]*dinv[j];}
      auto out=infer();
      for(int y=0;y<C;++y) for(int x=0;x<C;++x) reference[g.at(py+y,px+x)]=out[y*C+x];
    }
    B.vmult(actual,residual); actual-=reference;
    double rel=actual.l2_norm()/std::max(reference.l2_norm(),1e-30);
    std::cout<<std::scientific<<std::setprecision(12)
      <<"Grid: "<<g.side<<" x "<<g.side<<"\nPatches: "<<patches
      <<"\nB stored entries: "<<B.n_nonzero_elements()<<"\nProbing calls: "<<25*patches
      <<"\nReconstruction + verification seconds: "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()
      <<"\nReconstruction relative defect: "<<rel<<"\nMaximum absolute defect: "<<actual.linfty_norm()<<std::endl;
    AssertThrow(std::isfinite(rel)&&rel<1e-5,dealii::ExcMessage("Reconstruction verification failed"));
    std::cout<<"NATIVE C9 RECONSTRUCTION: PASS"<<std::endl;
  }
};
}
