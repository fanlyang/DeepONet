#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_out.h>
#include <iostream>
#include <fstream>
#include <cmath>
#include <filesystem>
using namespace dealii;

void first_grid()
  {
    /*triangulation" in the deal.II language is synonymous with "mesh" 
    and is to be understood separate from its linguistic origin.
    */
    Triangulation<2> triangulation;

    /*interval [0,1]^dim 
     reference pass
    */

    // creat triangle mesh
    GridGenerator::reference_cell(triangulation, ReferenceCells::Triangle);

    /*2^dim×times = 16*16 */
    triangulation.refine_global(4);

    std::ofstream out("../output/grid-1.svg");
    GridOut       grid_out;
    grid_out.write_svg(triangulation, out);
    std::cout << "Grid written to grid-1.svg" << std::endl;
  }

  /*
void second_grid()
{
    Triangulation<2> triangulation;

    const Point<2> center(1,0);
    const double inner_radius = 0.5;
    const double outer_radius = 1.0;

    GridGenerator::hyper_shell(
        triangulation,
        center,
        inner_radius,
        outer_radius,
        10);


    for (unsigned int step = 0; step < 5; ++step)
    {
        for (const auto &cell : triangulation.active_cell_iterators())
        {
            for (const auto v : cell->vertex_indices())
            {
                const double distance_from_center =
                    center.distance(cell->vertex(v));

                if (std::fabs(distance_from_center - inner_radius)
                    <= 1e-6 * inner_radius)
                {
                    cell->set_refine_flag();
                    break;
                }
            }
        }

        triangulation.execute_coarsening_and_refinement();
    }


    std::ofstream out("output/grid-2.svg");
    GridOut grid_out;
    grid_out.write_svg(triangulation, out);

    std::cout << "Grid written to output/grid-2.svg" << std::endl;
}

*/

  int main()
  {
    std::filesystem::create_directory("../output");
    first_grid();
   // second_grid();
  }  