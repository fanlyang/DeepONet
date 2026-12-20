#pragma once
#include <deal.II/base/point.h>
#include <deal.II/base/types.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/exceptions.h>
#include <vector>
#include <cmath>
#include <limits>

namespace native_c9 {
using Index = dealii::types::global_dof_index;
struct Grid {
  unsigned int side;
  std::vector<Index> M;
  std::vector<int> gx, gy;
  std::vector<double> xi, eta;
  int wrap(int i) const { int s=static_cast<int>(side); return (i%s+s)%s; }
  Index at(int y,int x) const { return M[wrap(y)*side+wrap(x)]; }
  explicit Grid(const std::vector<dealii::Point<3>>& points)
    : side(std::lround(std::sqrt(points.size()))), M(points.size(),dealii::numbers::invalid_dof_index),
      gx(points.size()),gy(points.size()),xi(points.size()),eta(points.size()) {
    AssertThrow(side>=32 && side%32==0 && size_t(side)*side==points.size(),dealii::ExcMessage("Expected square grid with side divisible by 32"));
    const double scale=side/(2*std::acos(-1.0));
    for(size_t k=0;k<points.size();++k) {
      const auto &p=points[k];
      xi[k]=std::atan2(p[2],p[0]); eta[k]=std::atan2(p[1],std::hypot(p[0],p[2])-2.0);
      double x=xi[k]*scale,y=eta[k]*scale;
      AssertThrow(std::abs(x-std::round(x))<1e-7 && std::abs(y-std::round(y))<1e-7,dealii::ExcMessage("Nonuniform angular grid"));
      gx[k]=wrap(std::lround(x)); gy[k]=wrap(std::lround(y));
      auto &slot=M[gy[k]*side+gx[k]];
      AssertThrow(slot==dealii::numbers::invalid_dof_index,dealii::ExcMessage("Duplicate grid node")); slot=k;
    }
  }
};
}
