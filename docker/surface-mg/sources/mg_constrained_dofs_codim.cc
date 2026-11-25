// ------------------------------------------------------------------------
//
// SPDX-License-Identifier: LGPL-2.1-or-later
// Copyright (C) 2003 - 2025 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Part of the source code is dual licensed under Apache-2.0 WITH
// LLVM-exception OR LGPL-2.1-or-later. Detailed license information
// governing the source code and code contributions can be found in
// LICENSE.md and CONTRIBUTING.md at the top level directory of deal.II.
//
// ------------------------------------------------------------------------

#include <deal.II/dofs/dof_tools.h>
#include <deal.II/grid/manifold.h>
#include <deal.II/multigrid/mg_constrained_dofs.h>
#include <deal.II/multigrid/mg_tools.h>
#include <set>

DEAL_II_NAMESPACE_OPEN

template <int dim, int spacedim>
void MGConstrainedDoFs::initialize(
  const DoFHandler<dim, spacedim> &dof,
  const MGLevelObject<IndexSet>   &level_relevant_dofs)
{
  boundary_indices.clear();
  refinement_edge_indices.clear();
  level_constraints.clear();
  user_constraints.clear();

  const unsigned int nlevels   =
    dof.get_triangulation().n_global_levels();

  const unsigned int min_level =
    level_relevant_dofs.min_level();

  const unsigned int max_level =
    (level_relevant_dofs.max_level() == 0) ?
      nlevels - 1 :
      level_relevant_dofs.max_level();

  const bool use_provided_level_relevant_dofs =
    (level_relevant_dofs.max_level() > 0);

  refinement_edge_indices.resize(nlevels);
  level_constraints.resize(nlevels);
  user_constraints.resize(nlevels);

  for (unsigned int l = min_level; l <= max_level; ++l)
    {
      if (use_provided_level_relevant_dofs)
        {
          level_constraints[l].reinit(
            dof.locally_owned_mg_dofs(l),
            level_relevant_dofs[l]);
        }
      else
        {
          const IndexSet relevant_dofs =
            DoFTools::extract_locally_relevant_level_dofs(dof, l);

          level_constraints[l].reinit(
            dof.locally_owned_mg_dofs(l),
            relevant_dofs);
        }
    }

  const IdentityMatrix transformation(
    dof.get_fe().n_dofs_per_face());

  const ComponentMask component_mask;
  const double periodicity_factor = 1.0;

  for (const auto &[first_cell, second_cell] :
       dof.get_triangulation().get_periodic_face_map())
    {
      if (first_cell.first->is_artificial_on_level())
        continue;

      if (second_cell.first.first->is_artificial_on_level())
        continue;

      if (first_cell.first->level() !=
          second_cell.first.first->level())
        continue;

      DoFTools::internal::set_periodicity_constraints(
        first_cell.first
          ->as_dof_handler_level_iterator(dof)
          ->face(first_cell.second),

        second_cell.first.first
          ->as_dof_handler_level_iterator(dof)
          ->face(second_cell.first.second),

        transformation,
        level_constraints[first_cell.first->level()],
        component_mask,
        second_cell.second,
        periodicity_factor,
        first_cell.first->level());
    }

  for (unsigned int l = min_level; l <= max_level; ++l)
    {
      level_constraints[l].close();

      refinement_edge_indices[l] =
        IndexSet(dof.n_dofs(l));
    }

  MGTools::extract_inner_interface_dofs(
    dof,
    refinement_edge_indices);
}


// Explicit instantiation for a 2D manifold embedded in 3D
template void
MGConstrainedDoFs::initialize<2, 3>(
  const DoFHandler<2, 3> &,
  const MGLevelObject<IndexSet> &);


DEAL_II_NAMESPACE_CLOSE
