#pragma once
#include "learned_smoother.h"
#include "block_jacobi.h"
#include "memory_monitor.h"
#include <deal.II/multigrid/mg_transfer.h>
#include <deal.II/base/mg_level_object.h>
#include <memory>
#include <chrono>
namespace native_c9 {
using Vec=dealii::Vector<double>; using Mat=dealii::SparseMatrix<double>; using Transfer=dealii::MGTransferPrebuilt<Vec>; using Clock=std::chrono::steady_clock;
inline std::string method="jacobi";
class VCycle {
 const dealii::MGLevelObject<Mat>& A; const Transfer& transfer;
 const std::vector<std::unique_ptr<LearnedOperator>>& learned;
 const std::vector<std::unique_ptr<BlockJacobi>>& blocks;
 const std::vector<std::unique_ptr<BlockJacobiLU>>& blocks_lu;
 const std::vector<Vec>& diagonal;
 dealii::FullMatrix<double> inverse;
public:
 double smooth_seconds=0, correction_seconds=0;
 VCycle(const dealii::MGLevelObject<Mat>& a,const Transfer& p,const std::vector<std::unique_ptr<LearnedOperator>>& b,const std::vector<std::unique_ptr<BlockJacobi>>& bj,const std::vector<std::unique_ptr<BlockJacobiLU>>& bl,const std::vector<Vec>& diag):A(a),transfer(p),learned(b),blocks(bj),blocks_lu(bl),diagonal(diag),inverse(a[3].m(),a[3].n()) {inverse.copy_from(A[3]); inverse.gauss_jordan();}
 void smooth(unsigned l,Vec& u,const Vec& f) {
  auto t=Clock::now(); Vec r(f.size()),d(f.size()); A[l].vmult(r,u); r.sadd(-1.,1.,f);
  auto c=Clock::now();
  if(method=="c9d") learned[l]->B.vmult(d,r);
  else if(method=="block_jacobi") blocks[l]->vmult(d,r);
  else if(method=="block_jacobi_lu") blocks_lu[l]->vmult(d,r);
  else for(Index i=0;i<r.size();++i) d[i]=diagonal[l][i]*r[i];
  correction_seconds+=std::chrono::duration<double>(Clock::now()-c).count(); u+=d; smooth_seconds+=std::chrono::duration<double>(Clock::now()-t).count();
 }
 void cycle(unsigned l,Vec& u,const Vec& f) {if(l==3){inverse.vmult(u,f);return;} smooth(l,u,f); Vec r(f.size()),fc(A[l-1].m()),ec(A[l-1].m()),ef(f.size()); A[l].vmult(r,u);r.sadd(-1.,1.,f);transfer.restrict_and_add(l,fc,r);cycle(l-1,ec,fc);transfer.prolongate(l,ef,ec);u+=ef;smooth(l,u,f);}
};
}
