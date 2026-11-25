// Milestone A compatibility probe, NOT the production solver.
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/utilities.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/manifold_lib.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#ifdef PROBE_ALGEBRA
#  include <deal.II/lac/affine_constraints.h>
#  include <deal.II/lac/dynamic_sparsity_pattern.h>
#  include <deal.II/lac/full_matrix.h>
#  include <deal.II/lac/generic_linear_algebra.h>
#  include <deal.II/lac/sparsity_tools.h>
#  include <deal.II/multigrid/mg_constrained_dofs.h>
#  include <deal.II/multigrid/mg_transfer.h>
#  ifdef PROBE_TRILINOS
namespace LA = dealii::LinearAlgebraTrilinos;
#  else
namespace LA = dealii::LinearAlgebraPETSc;
#  endif
#endif

using namespace dealii;

void require(const bool condition, const char *message)
{
  AssertThrow(condition, ExcMessage(message));
}

#ifdef PROBE_ALGEBRA
void probe_algebra(DoFHandler<2, 3> &dofs,
                   const FE_Q<2, 3> &fe,
                   const MappingQ<2, 3> &mapping)
{
  const auto comm = MPI_COMM_WORLD;
  const IndexSet owned = dofs.locally_owned_dofs();
  const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dofs);
  AffineConstraints<double> constraints;
  constraints.reinit(owned, relevant);
  DoFTools::make_hanging_node_constraints(dofs, constraints);
  constraints.close();
  LA::MPI::SparseMatrix matrix;
#  ifdef PROBE_TRILINOS
  TrilinosWrappers::SparsityPattern sparsity(owned, owned, relevant, comm);
  DoFTools::make_sparsity_pattern(dofs, sparsity, constraints, false);
  sparsity.compress();
  matrix.reinit(sparsity);
#  else
  DynamicSparsityPattern sparsity(relevant);
  DoFTools::make_sparsity_pattern(dofs, sparsity, constraints, false);
  SparsityTools::distribute_sparsity_pattern(sparsity, owned, comm, relevant);
  matrix.reinit(owned, owned, sparsity, comm);
#  endif
  // Small assembled surface reaction-diffusion operator with constant kappa=1.
  // This isolates codimension/backend compatibility from the manufactured PDE.
  FEValues<2, 3> values(mapping, fe, QGauss<2>(3),
                        update_values | update_gradients | update_JxW_values);
  FullMatrix<double> cell_matrix(fe.n_dofs_per_cell(), fe.n_dofs_per_cell());
  std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
  for (const auto &cell : dofs.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        values.reinit(cell);
        cell_matrix = 0.;
        for (unsigned int q = 0; q < values.n_quadrature_points; ++q)
          for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
            for (unsigned int j = 0; j < fe.n_dofs_per_cell(); ++j)
              cell_matrix(i, j) +=
                (values.shape_grad(i, q) * values.shape_grad(j, q) +
                 values.shape_value(i, q) * values.shape_value(j, q)) * values.JxW(q);
        cell->get_dof_indices(indices);
        constraints.distribute_local_to_global(cell_matrix, indices, matrix);
      }
  matrix.compress(VectorOperation::add);
  LA::MPI::Vector x, y, ax, ay, ghosts;
  x.reinit(owned, comm);
  y.reinit(owned, comm);
  ax.reinit(owned, comm);
  ay.reinit(owned, comm);
  for (const auto i : owned)
    {
      x[i] = std::sin(.17 * static_cast<double>(i)) + .2;
      y[i] = std::cos(.11 * static_cast<double>(i)) - .3;
    }
  x.compress(VectorOperation::insert);
  y.compress(VectorOperation::insert);
  ghosts.reinit(owned, relevant, comm);
  ghosts = x;
  ghosts.update_ghost_values();
  double ghost_error = 0.;
  for (const auto i : relevant)
    ghost_error = std::max(ghost_error,
      std::abs(ghosts[i] - (std::sin(.17 * static_cast<double>(i)) + .2)));
  require(Utilities::MPI::max(ghost_error, comm) < 1e-13, "Ghost exchange mismatch");
  matrix.vmult(ax, x);
  matrix.vmult(ay, y);
  const double xay = x * ay, yax = y * ax;
  require(std::abs(xay - yax) < 1e-11 * std::max({1., std::abs(xay), std::abs(yax)}),
          "Assembled surface matrix is not symmetric");
  require(x * ax > 0. && y * ay > 0., "Positive-energy spot check failed");
  // Positive energy of two vectors is a smoke test, not an SPD proof.
  // Analytical coercivity follows from integral(|grad v|^2 + v^2).
  MGConstrainedDoFs mg_constraints;
  mg_constraints.initialize(dofs);
  MGTransferPrebuilt<LA::MPI::Vector> transfer(mg_constraints);
  transfer.build(dofs); // Explicitly instantiate build<2,3> and backend linkage.
  const unsigned int levels = dofs.get_triangulation().n_global_levels();
  MGLevelObject<LA::MPI::Vector> level_vectors(0, levels - 1);
  transfer.copy_to_mg(dofs, level_vectors, x);
  LA::MPI::Vector roundtrip;
  roundtrip.reinit(owned, comm);
  transfer.copy_from_mg(dofs, roundtrip, level_vectors);
  roundtrip.add(-1., x);
  require(roundtrip.l2_norm() < 1e-12 * std::max(1., x.l2_norm()),
          "Active/level numbering round trip failed");
  for (unsigned int level = 1; level < levels; ++level)
    {
      LA::MPI::Vector c, f, pc, rf, ones, interpolated;
      c.reinit(dofs.locally_owned_mg_dofs(level - 1), comm);
      rf.reinit(dofs.locally_owned_mg_dofs(level - 1), comm);
      ones.reinit(dofs.locally_owned_mg_dofs(level - 1), comm);
      f.reinit(dofs.locally_owned_mg_dofs(level), comm);
      pc.reinit(dofs.locally_owned_mg_dofs(level), comm);
      interpolated.reinit(dofs.locally_owned_mg_dofs(level), comm);
      for (const auto i : dofs.locally_owned_mg_dofs(level - 1))
        c[i] = std::sin(.23 * static_cast<double>(i)) + .4;
      for (const auto i : dofs.locally_owned_mg_dofs(level))
        f[i] = std::cos(.19 * static_cast<double>(i)) - .1;
      c.compress(VectorOperation::insert);
      f.compress(VectorOperation::insert);
      rf = 0.;
      transfer.prolongate(level, pc, c);
      transfer.restrict_and_add(level, rf, f);
      const double lhs = pc * f, rhs = c * rf;
      const double relative = std::abs(lhs - rhs) /
        std::max(1., pc.l2_norm() * f.l2_norm() + c.l2_norm() * rf.l2_norm());
      require(relative < 1e-12, "Distributed transfer adjoint check failed");
      // Verify additive restriction separately from the zero-destination case.
      LA::MPI::Vector r_add;
      r_add.reinit(dofs.locally_owned_mg_dofs(level - 1), comm);
      r_add = .375;
      transfer.restrict_and_add(level, r_add, f);
      double additive_error = 0.;
      for (const auto i : dofs.locally_owned_mg_dofs(level - 1))
        additive_error = std::max(additive_error,
                                  std::abs(r_add[i] - (rf[i] + .375)));
      require(Utilities::MPI::max(additive_error, comm) <
                1e-11 * std::max(1., rf.l2_norm()),
              "Restriction did not preserve the destination");
      ones = 1.;
      transfer.prolongate(level, interpolated, ones);
      double constant_error = 0.;
      for (const auto i : dofs.locally_owned_mg_dofs(level))
        constant_error = std::max(constant_error, std::abs(interpolated[i] - 1.));
      require(Utilities::MPI::max(constant_error, comm) < 1e-12,
              "Prolongation did not preserve constants");
      if (Utilities::MPI::this_mpi_process(comm) == 0)
        std::cout << "transfer level=" << level << " adjoint_error=" << relative << " PASS\n";
    }
  if (Utilities::MPI::this_mpi_process(comm) == 0)
    std::cout << "distributed_surface_assembly_ghosts_transfer PASS\n";
}
#endif

int main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  try
    {
      const auto comm = MPI_COMM_WORLD;
      using Mesh = parallel::distributed::Triangulation<2, 3>;
      Mesh mesh(comm, Triangulation<2, 3>::limit_level_difference_at_vertices,
                Mesh::construct_multigrid_hierarchy);
      GridGenerator::torus(mesh, 2., 1.);
      mesh.set_all_manifold_ids(0);
      mesh.set_manifold(0, TorusManifold<2>(2., 1.));
      mesh.refine_global(2);
      FE_Q<2, 3> fe(1);
      MappingQ<2, 3> mapping(1);
      DoFHandler<2, 3> dofs(mesh);
      dofs.distribute_dofs(fe);
      dofs.distribute_mg_dofs();
      require(Utilities::MPI::sum(dofs.locally_owned_dofs().n_elements(), comm) ==
              dofs.n_dofs(), "Active DoF ownership mismatch");
      for (unsigned int level = 0; level < mesh.n_global_levels(); ++level)
        require(Utilities::MPI::sum(dofs.locally_owned_mg_dofs(level).n_elements(), comm) ==
                dofs.n_dofs(level), "Level DoF ownership mismatch");
      FEValues<2, 3> values(mapping, fe, QGauss<2>(3),
                            update_gradients | update_normal_vectors | update_JxW_values);
      double area = 0., tangent_error = 0.;
      unsigned int boundary_faces = 0;
      for (const auto &cell : dofs.active_cell_iterators())
        if (cell->is_locally_owned())
          {
            for (unsigned int face = 0; face < GeometryInfo<2>::faces_per_cell; ++face)
              boundary_faces += cell->face(face)->at_boundary();
            values.reinit(cell);
            for (unsigned int q = 0; q < values.n_quadrature_points; ++q)
              {
                require(std::isfinite(values.JxW(q)) && values.JxW(q) > 0.,
                        "Invalid surface Jacobian");
                area += values.JxW(q);
                for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
                  tangent_error = std::max(tangent_error,
                    std::abs(values.shape_grad(i, q) * values.normal_vector(q)));
              }
          }
      const double global_area = Utilities::MPI::sum(area, comm);
      const double exact_area = 8. * std::acos(-1.) * std::acos(-1.);
      require(Utilities::MPI::sum(boundary_faces, comm) == 0, "Torus has boundary faces");
      require(std::abs(global_area / exact_area - 1.) < .15,
              "Surface area is inconsistent with a refined Q1 torus");
      require(Utilities::MPI::max(tangent_error, comm) < 1e-11,
              "Shape gradients are not tangential");
      if (Utilities::MPI::this_mpi_process(comm) == 0)
        std::cout << "surface_mesh dofs=" << dofs.n_dofs()
                  << " levels=" << mesh.n_global_levels() << " area=" << global_area << " PASS\n";
#ifdef PROBE_ALGEBRA
      probe_algebra(dofs, fe, mapping);
#endif
      return 0;
    }
  catch (const std::exception &error)
    {
      std::cerr << "Compatibility probe failed: " << error.what() << '\n';
      MPI_Abort(MPI_COMM_WORLD, 1);
      return 1;
    }
}
