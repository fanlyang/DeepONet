#include "distributed_learned_operator.h"
/* ------------------------------------------------------------------------
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Laplace-Beltrami problem on a torus,
 * solved with geometric multigrid preconditioned CG.
 *
 * Reference: deal.II step-38
 *
 * ------------------------------------------------------------------------ */

#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/utilities.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/multigrid/mg_constrained_dofs.h>
#include <deal.II/multigrid/mg_coarse.h>
#include <deal.II/multigrid/mg_matrix.h>
#include <deal.II/multigrid/mg_smoother.h>
#include <deal.II/multigrid/mg_tools.h>
#include <deal.II/multigrid/mg_transfer.h>
#include <deal.II/multigrid/multigrid.h>

#include <deal.II/meshworker/mesh_loop.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <deal.II/distributed/tria.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/base/mpi.h>
#include <memory>
#include "memory_monitor.h"
#include <cmath>
#include <limits>
#include <map>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>


namespace LaplaceBeltrami
{
  using namespace dealii;


  /* ==================================================================
   *
   * 1. The problem
   *
   * We solve the surface (Laplace-Beltrami) problem
   *
   *     -div_g(kappa grad_g u) + u = f
   *
   * on the torus, where grad_g and div_g are the gradient and the
   * divergence induced by the surface metric.
   *
   * The torus of major radius R and minor radius r is parametrised by
   * the two angles
   *
   *     xi  : angle around the large circle,
   *     eta : angle around the small circle,
   *
   * with
   *
   *     x = (R + r cos(eta)) cos(xi)
   *     y = r sin(eta)
   *     z = (R + r cos(eta)) sin(xi)
   *
   * and has the metric scale factors
   *
   *     h_xi  = R + r cos(eta),      h_eta = r.
   *
   * The coefficient and the exact solution are
   *
   *     kappa(xi, eta) = 1.1 + sin^2(xi) cos^2(eta)
   *     u(xi, eta)     = sin(xi) sin(eta).
   *
   * ================================================================== */

  namespace TorusGeometry
  {
    // Major and minor radius of the torus.
    constexpr double R = 2.0;
    constexpr double r = 1.0;

    // Offset in kappa(xi, eta) = kappa_0 + sin^2(xi) cos^2(eta).
    constexpr double kappa_0 = 1.1;


    // The two angle coordinates of a point on the torus. Note that they
    // are only defined modulo 2*pi: the torus is closed, and the branch
    // cut at eta = +-pi is a coordinate artifact, not a boundary.
    struct Angles
    {
      double xi;
      double eta;
    };


    // Map a Cartesian point on the torus to its angle coordinates.
    inline Angles angles_of(const Point<3> &p)
    {
      const double rho = std::sqrt(p[0] * p[0] + p[2] * p[2]);

      Angles angles;
      angles.xi  = std::atan2(p[2], p[0]);
      angles.eta = std::atan2(p[1], rho - R);

      return angles;
    }


    // Metric scale factor in the xi direction. The one in the eta
    // direction is the constant r.
    inline double h_xi(const double eta)
    {
      return R + r * std::cos(eta);
    }


    // kappa(xi, eta) = kappa_0 + sin^2(xi) cos^2(eta)
    inline double kappa(const double xi, const double eta)
    {
      const double sin_xi  = std::sin(xi);
      const double cos_eta = std::cos(eta);

      return kappa_0 + sin_xi * sin_xi * cos_eta * cos_eta;
    }
  } // namespace TorusGeometry


  // Coefficient of the zero-order term of the PDE.
  constexpr double reaction_coefficient = 1.0;


  /* ==================================================================
   *
   * 2. Exact solution
   *
   *     u(xi, eta) = sin(xi) sin(eta)
   *
   * Only the case of a two-dimensional surface in three-dimensional
   * space (spacedim == 3) is implemented.
   *
   * ================================================================== */

  template <int spacedim>
  class ExactSolution : public Function<spacedim>
  {
  public:
    ExactSolution()
      : Function<spacedim>(1)
    {}

    virtual double value(const Point<spacedim> &p,
                         const unsigned int component = 0) const override;

    virtual Tensor<1, spacedim>
    gradient(const Point<spacedim> &p,
             const unsigned int component = 0) const override;
  };


  template <>
  double ExactSolution<3>::value(const Point<3> &p, const unsigned int) const
  {
    const TorusGeometry::Angles angles = TorusGeometry::angles_of(p);

    return std::sin(angles.xi) * std::sin(angles.eta);
  }


  template <>
  Tensor<1, 3> ExactSolution<3>::gradient(const Point<3> &p,
                                          const unsigned int) const
  {
    const TorusGeometry::Angles angles = TorusGeometry::angles_of(p);

    const double sin_xi  = std::sin(angles.xi);
    const double cos_xi  = std::cos(angles.xi);
    const double sin_eta = std::sin(angles.eta);
    const double cos_eta = std::cos(angles.eta);

    // Derivatives of u with respect to the angle coordinates.
    const double u_xi  = cos_xi * sin_eta;
    const double u_eta = sin_xi * cos_eta;

    // Orthonormal tangent vectors d/dxi and d/deta, written in
    // Cartesian coordinates.
    Tensor<1, 3> e_xi;
    e_xi[0] = -sin_xi;
    e_xi[1] = 0.0;
    e_xi[2] = cos_xi;

    Tensor<1, 3> e_eta;
    e_eta[0] = -sin_eta * cos_xi;
    e_eta[1] = cos_eta;
    e_eta[2] = -sin_eta * sin_xi;

    // grad_g u = (1/h_xi) du/dxi e_xi + (1/r) du/deta e_eta
    Tensor<1, 3> grad_u;
    for (unsigned int d = 0; d < 3; ++d)
      grad_u[d] = (u_xi / TorusGeometry::h_xi(angles.eta)) * e_xi[d] +
                  (u_eta / TorusGeometry::r) * e_eta[d];

    return grad_u;
  }


  /* ==================================================================
   *
   * 3. Right-hand side
   *
   *     f = -div_g(kappa grad_g u) + u
   *
   * In the angle coordinates, the surface divergence of a field
   * (a_xi, a_eta) reads
   *
   *     div_g(a) = 1/(h_xi r) [ d/dxi (r a_xi) + d/deta (h_xi a_eta) ],
   *
   * which gives
   *
   *     -div_g(kappa grad_g u)
   *
   *       = -1/(h_xi r) [ d/dxi ( (r/h_xi) kappa u_xi )
   *                       + d/deta ( (h_xi/r) kappa u_eta ) ].
   *
   * ================================================================== */

  template <int spacedim>
  class RightHandSide : public Function<spacedim>
  {
  public:
    RightHandSide()
      : Function<spacedim>(1)
    {}

    virtual double value(const Point<spacedim> &p,
                         const unsigned int component = 0) const override;
  };


  template <>
  double RightHandSide<3>::value(const Point<3> &p, const unsigned int) const
  {
    const TorusGeometry::Angles angles = TorusGeometry::angles_of(p);

    const double sin_xi  = std::sin(angles.xi);
    const double cos_xi  = std::cos(angles.xi);
    const double sin_eta = std::sin(angles.eta);
    const double cos_eta = std::cos(angles.eta);

    // Metric scale factor and its eta derivative.
    const double h = TorusGeometry::h_xi(angles.eta);
    const double dh_deta = -TorusGeometry::r * sin_eta;

    // kappa and its angle derivatives.
    const double kappa = TorusGeometry::kappa(angles.xi, angles.eta);

    const double kappa_xi = 2.0 * sin_xi * cos_xi * cos_eta * cos_eta;

    const double kappa_eta = -2.0 * sin_xi * sin_xi * cos_eta * sin_eta;

    // u and its second angle derivatives.
    const double u_xi     = cos_xi * sin_eta;
    const double u_eta    = sin_xi * cos_eta;
    const double u_xixi   = -sin_xi * sin_eta;
    const double u_etaeta = -sin_xi * sin_eta;

    const double xi_part = (kappa_xi * u_xi + kappa * u_xixi) / (h * h);

    const double eta_part = (dh_deta * kappa * u_eta + h * kappa_eta * u_eta +
                             h * kappa * u_etaeta) /
                            (h * TorusGeometry::r * TorusGeometry::r);

    const double minus_divergence = -(xi_part + eta_part);

    const double reaction = sin_xi * sin_eta;

    return minus_divergence + reaction;
  }


}
using namespace dealii;
using DistMatrix=TrilinosWrappers::SparseMatrix;
using DistVector=TrilinosWrappers::MPI::Vector;
using Transfer=MGTransferPrebuilt<DistVector>;
const MPI_Comm comm=MPI_COMM_WORLD;
struct Solver {
 parallel::distributed::Triangulation<2,3> tria;
 FE_Q<2,3> fe{1}; MappingQ<2,3> mapping{1}; DoFHandler<2,3> dh;
 MGConstrainedDoFs constraints;
 MGLevelObject<DistMatrix> A;
 MGLevelObject<DistMatrix> B_theta;
 std::string method = "jacobi";
 double learned_setup_time = 0.0;
 double jacobi_setup_time = 0.0;
 MGLevelObject<DistVector> diag;
 MGLevelObject<IndexSet> owned;
 Transfer transfer;
 FullMatrix<double> inverse;
 DistVector rhs;
 double smooth_time=0, correction_time=0, coarse_time=0, transfer_time=0;
 unsigned L;
 Solver(unsigned l):tria(comm,Triangulation<2,3>::limit_level_difference_at_vertices,parallel::distributed::Triangulation<2,3>::construct_multigrid_hierarchy),dh(tria),transfer(constraints),L(l) {}
 void init(DistVector &v,unsigned l) {v.reinit(owned[l],comm);}
 void assemble(){
  GridGenerator::torus(tria,2.,1.); TorusManifold<2> manifold(2.,1.); tria.set_all_manifold_ids(0); tria.set_manifold(0,manifold); tria.refine_global(L);
  dh.distribute_dofs(fe); dh.distribute_mg_dofs(); constraints.initialize(dh);
  A.resize(3,L);
 B_theta.resize(3,L);
 diag.resize(3,L);
 owned.resize(3,L);
  FEValues<2,3> fv(mapping,fe,QGauss<2>(3),update_values|update_gradients|update_quadrature_points|update_JxW_values);
  LaplaceBeltrami::RightHandSide<3> f;
  std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
  for(unsigned l=3;l<=L;++l){
   owned[l]=dh.locally_owned_mg_dofs(l);
   const IndexSet relevant = DoFTools::extract_locally_relevant_level_dofs(dh,l);
   DynamicSparsityPattern dsp(relevant);
   MGTools::make_sparsity_pattern(dh,dsp,l);
   SparsityTools::distribute_sparsity_pattern(dsp,owned[l],comm,relevant);
   A[l].reinit(owned[l],owned[l],dsp,comm);
   if(l==L) init(rhs,l);
   for(auto cell=dh.begin_mg(l);cell!=dh.end_mg(l);++cell){
    if(cell->level_subdomain_id()!=Utilities::MPI::this_mpi_process(comm)) continue;
    cell->get_mg_dof_indices(ids); fv.reinit(cell);
    FullMatrix<double> a(ids.size(),ids.size()); Vector<double> b(ids.size());
    for(unsigned q=0;q<fv.n_quadrature_points;++q){
     auto p=fv.quadrature_point(q); auto ang=LaplaceBeltrami::TorusGeometry::angles_of(p); double k=LaplaceBeltrami::TorusGeometry::kappa(ang.xi,ang.eta);
     for(unsigned i=0;i<ids.size();++i){
      for(unsigned j=0;j<ids.size();++j) a(i,j)+=(k*(fv.shape_grad(i,q)*fv.shape_grad(j,q))+fv.shape_value(i,q)*fv.shape_value(j,q))*fv.JxW(q);
      if(l==L) b[i]+=f.value(p)*fv.shape_value(i,q)*fv.JxW(q);
     }
    }
    A[l].add(ids,a); if(l==L) rhs.add(ids,b);
   }
   A[l].compress(VectorOperation::add); if(l==L) rhs.compress(VectorOperation::add);
   
if (l > 3 && method == "jacobi")
{
    MPI_Barrier(comm);
    const double t_jacobi = MPI_Wtime();

    init(diag[l], l);

    for (auto i : owned[l])
        diag[l][i] = (2. / 3.) / A[l].diag_element(i);

    diag[l].compress(VectorOperation::insert);

    jacobi_setup_time += MPI_Wtime() - t_jacobi;
}

  }
  
  if (method == "c9d")
  {
    MPI_Barrier(comm);
    const double t = MPI_Wtime();

    distributed_c9::DistributedLearnedBuilder builder(
        "models/C9_D_float32.onnx");

    for (unsigned l=4; l<=L; ++l)
    {
      builder.build(
          A[l],
          dh,
          mapping,
          owned[l],
          l,
          comm,
          B_theta[l]);
    }

    learned_setup_time =
        Utilities::MPI::max(MPI_Wtime()-t,comm);

    if (Utilities::MPI::this_mpi_process(comm)==0)
      std::cout
          << "Total learned setup seconds: "
          << learned_setup_time << std::endl;
  }

  
if (method == "jacobi")
{
    const double jacobi_global =
        Utilities::MPI::max(jacobi_setup_time, comm);

    if (Utilities::MPI::this_mpi_process(comm) == 0)
        std::cout << std::scientific
                  << std::setprecision(12)
                  << "Total Jacobi setup seconds: "
                  << jacobi_global << std::endl;
}

transfer.build(dh);
  const unsigned n=dh.n_dofs(3); std::vector<double> dense(n*n,0.);
  for(auto i:owned[3]) for(auto e=A[3].begin(i);e!=A[3].end(i);++e) dense[i*n+e->column()]=e->value();
  MPI_Allreduce(MPI_IN_PLACE,dense.data(),dense.size(),MPI_DOUBLE,MPI_SUM,comm);
  inverse.reinit(n,n); for(unsigned i=0;i<n;++i) for(unsigned j=0;j<n;++j) inverse(i,j)=dense[i*n+j]; inverse.gauss_jordan();
 }
 void residual(unsigned l,DistVector &r,const DistVector &u,const DistVector &f){A[l].vmult(r,u);r.sadd(-1.,1.,f);}
 void smooth(unsigned l,
             DistVector &u,
             const DistVector &f)
 {
   const double t = MPI_Wtime();

   DistVector r, d;
   init(r, l);
   init(d, l);

   residual(l, r, u, f);

   const double c = MPI_Wtime();

   if (method == "c9d")
   {
     B_theta[l].vmult(d, r);
   }
   else
   {
     for (auto i : owned[l])
     {
       d[i] = diag[l][i] * r[i];
     }
   }

   u += d;

   correction_time += MPI_Wtime() - c;
   smooth_time += MPI_Wtime() - t;
 }

 void cycle(unsigned l,DistVector &u,const DistVector &f){
  if(l==3){double t=MPI_Wtime(); unsigned n=dh.n_dofs(3); Vector<double> b(n),x(n);for(auto i:owned[3]) b[i]=f[i];MPI_Allreduce(MPI_IN_PLACE,b.begin(),n,MPI_DOUBLE,MPI_SUM,comm);inverse.vmult(x,b);for(auto i:owned[3]) u[i]=x[i];coarse_time+=MPI_Wtime()-t;return;}
  smooth(l,u,f); DistVector r,fc,ec,ef;init(r,l);init(fc,l-1);init(ec,l-1);init(ef,l);residual(l,r,u,f);double t=MPI_Wtime();transfer.restrict_and_add(l,fc,r);transfer_time+=MPI_Wtime()-t;cycle(l-1,ec,fc);t=MPI_Wtime();transfer.prolongate(l,ef,ec);transfer_time+=MPI_Wtime()-t;u+=ef;smooth(l,u,f);
 }
 
 
void compute_fem_error(const DistVector &u)
{
    const unsigned int n = dh.n_dofs(L);
    const unsigned int rank =
        Utilities::MPI::this_mpi_process(comm);

    // Gather the global finest-level solution.
    Vector<double> global_u(n);

    for (auto i : owned[L])
        global_u[i] = u[i];

    MPI_Allreduce(
        MPI_IN_PLACE,
        global_u.begin(),
        n,
        MPI_DOUBLE,
        MPI_SUM,
        comm);

    LaplaceBeltrami::ExactSolution<3> exact;

    QGauss<2> quadrature(3);

    FEValues<2,3> fv(
        mapping,
        fe,
        quadrature,
        update_values |
        update_gradients |
        update_quadrature_points |
        update_JxW_values |
        update_normal_vectors);

    std::vector<types::global_dof_index>
        indices(fe.n_dofs_per_cell());

    double local_l2_squared = 0.;
    double local_h1_squared = 0.;

    unsigned int local_cells = 0;

    // Same cell ownership as in assemble().
    for (auto cell = dh.begin_mg(L);
         cell != dh.end_mg(L); ++cell)
    {
        if (cell->level_subdomain_id() != rank)
            continue;

        cell->get_mg_dof_indices(indices);

        for (auto i : indices)
            AssertThrow(
                i < n,
                ExcMessage("Invalid owned MG DoF index"));

        fv.reinit(cell);

        ++local_cells;

        for (unsigned int q = 0;
             q < fv.n_quadrature_points; ++q)
        {
            double uh = 0.;
            Tensor<1,3> grad_uh;

            for (unsigned int i = 0;
                 i < indices.size(); ++i)
            {
                const double ui = global_u[indices[i]];

                uh += ui * fv.shape_value(i,q);
                grad_uh += ui * fv.shape_grad(i,q);
            }

            const auto &point = fv.quadrature_point(q);

            const double value_error =
                exact.value(point) - uh;

            // Project the exact gradient onto the
            // tangent plane of the discrete surface.
            const Tensor<1,3> normal =
                fv.normal_vector(q);

            Tensor<1,3> exact_grad =
                exact.gradient(point);

            exact_grad -=
                (exact_grad * normal) * normal;

            const Tensor<1,3> gradient_error =
                exact_grad - grad_uh;

            local_l2_squared +=
                value_error * value_error * fv.JxW(q);

            local_h1_squared +=
                gradient_error.norm_square() * fv.JxW(q);
        }
    }

    // Global integration over all MPI ranks.
    const double global_l2_squared =
        Utilities::MPI::sum(local_l2_squared, comm);

    const double global_h1_squared =
        Utilities::MPI::sum(local_h1_squared, comm);

    const unsigned int global_cells =
        Utilities::MPI::sum(local_cells, comm);

    AssertThrow(
        global_cells == tria.n_global_active_cells(),
        ExcMessage("Incorrect global cell coverage"));

    AssertThrow(
        std::isfinite(global_l2_squared) &&
        std::isfinite(global_h1_squared) &&
        global_l2_squared >= 0. &&
        global_h1_squared >= 0.,
        ExcMessage("Invalid FEM error"));

    if (rank == 0)
    {
        std::cout << std::scientific
                  << std::setprecision(16)
                  << "Integrated cells: "
                  << global_cells << "\n"
                  << "L2 error: "
                  << std::sqrt(global_l2_squared) << "\n"
                  << "H1 seminorm error: "
                  << std::sqrt(global_h1_squared)
                  << std::endl;
    }
}

void run(){
  double t=MPI_Wtime();assemble();double setup=Utilities::MPI::max(MPI_Wtime()-t,comm);DistVector u,r;init(u,L);init(r,L);double fn=rhs.l2_norm();AssertThrow(fn>0,ExcMessage("Zero RHS"));double rel=1.;unsigned it=0;
    std::vector<double> history{1.0};
    history.reserve(201);
    MPI_Barrier(comm);t=MPI_Wtime();while(it<200 && rel>1e-8 && std::isfinite(rel)){cycle(L,u,rhs);residual(L,r,u,rhs);rel=r.l2_norm()/fn;++it;
    if (Utilities::MPI::this_mpi_process(comm)==0)
      history.emplace_back(rel);}
  double solve=Utilities::MPI::max(MPI_Wtime()-t,comm);

    if (Utilities::MPI::this_mpi_process(comm)==0)
      for (unsigned k=0; k<history.size(); ++k)
        std::cout << "Cycle " << k
                  << " | Relative residual: "
                  << std::scientific
                  << std::setprecision(12)
                  << history[k] << std::endl;
    double sm=Utilities::MPI::max(smooth_time,comm),co=Utilities::MPI::max(correction_time,comm),ct=Utilities::MPI::max(coarse_time,comm),tr=Utilities::MPI::max(transfer_time,comm);double rss=native_c9::rss("VmRSS"),peak=native_c9::rss("VmHWM");double maxrss=Utilities::MPI::max(rss,comm),sumrss=Utilities::MPI::sum(rss,comm),maxpeak=Utilities::MPI::max(peak,comm);
  if(Utilities::MPI::this_mpi_process(comm)==0) std::cout<<std::setprecision(12)<<"Global DoFs: "<<dh.n_dofs(L)<<"\nCoarse DoFs: "<<dh.n_dofs(3)<<"\nSetup seconds: "<<setup<<"\nCycles: "<<it<<"\nSolve seconds: "<<solve<<"\nSmoothing seconds: "<<sm<<"\nCorrection seconds: "<<co<<"\nCoarse seconds: "<<ct<<"\nTransfer seconds: "<<tr<<"\nMax RSS MiB: "<<maxrss<<"\nSum RSS MiB: "<<sumrss<<"\nMax peak RSS MiB: "<<maxpeak<<"\nLevel relative residual: "<<rel<<"\nConvergence: "<<(rel<=1e-8?"PASS":"FAIL")<<std::endl;
  AssertThrow(std::isfinite(rel)&&rel<=1e-8,ExcMessage("No convergence"));
  compute_fem_error(u);
 }
};
int main(int argc,char **argv){Utilities::MPI::MPI_InitFinalize mpi(argc,argv,1);try{AssertThrow(argc==4 && std::string(argv[1])=="1" && (std::string(argv[3])=="jacobi" ||
       std::string(argv[3])=="c9d"),ExcMessage("Usage: solver 1 number_of_levels jacobi|c9d"));int levels=std::stoi(argv[2]);AssertThrow(levels>=5&&levels<=9,ExcMessage("Levels must be 5..9"));Solver s(levels-1);
    s.method = argv[3];

    if (Utilities::MPI::this_mpi_process(comm)==0)
      std::cout << "Method: " << s.method << std::endl;

    s.run();return 0;}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;MPI_Abort(comm,1);return 1;}}
