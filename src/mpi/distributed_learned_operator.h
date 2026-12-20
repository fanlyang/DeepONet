#pragma once

#include "structured_mapping.h"

#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/base/mpi.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/mapping.h>

#include <onnxruntime_cxx_api.h>

#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <cstring>
#include <limits>

namespace distributed_c9 {

using namespace dealii;
using Index = types::global_dof_index;
using Matrix = TrilinosWrappers::SparseMatrix;

struct Entry
{
    Index row;
    Index col;
    double value;
};

// --------------------------------------------------
// 1. Reconstruct the global structured grid
// --------------------------------------------------

inline native_c9::Grid build_grid(
    const DoFHandler<2,3> &dh,
    const Mapping<2,3> &mapping,
    const IndexSet &owned,
    const unsigned level,
    MPI_Comm comm)
{
    const Index n = dh.n_dofs(level);

    std::vector<double> xyz(3*n, 0.0);
    std::vector<int> seen(n, 0);

    std::vector<Index> ids(
        dh.get_fe().n_dofs_per_cell());

    const auto &support =
        dh.get_fe().get_unit_support_points();

    for (auto cell = dh.begin_mg(level);
         cell != dh.end_mg(level); ++cell)
    {
        if (cell->level_subdomain_id() ==
            numbers::artificial_subdomain_id)
            continue;

        cell->get_mg_dof_indices(ids);

        for (unsigned a=0; a<ids.size(); ++a)
        {
            const Index i = ids[a];

            if (!owned.is_element(i) || seen[i])
                continue;

            const auto x =
                mapping.transform_unit_to_real_cell(
                    cell, support[a]);

            for (unsigned d=0; d<3; ++d)
                xyz[3*i+d] = x[d];

            seen[i] = 1;
        }
    }

    MPI_Allreduce(
        MPI_IN_PLACE, xyz.data(),
        xyz.size(), MPI_DOUBLE, MPI_SUM, comm);

    MPI_Allreduce(
        MPI_IN_PLACE, seen.data(),
        seen.size(), MPI_INT, MPI_SUM, comm);

    std::vector<Point<3>> points(n);

    for (Index i=0; i<n; ++i)
    {
        AssertThrow(
            seen[i]==1,
            ExcMessage("Missing or duplicate DoF coordinate"));

        points[i] = Point<3>(
            xyz[3*i],
            xyz[3*i+1],
            xyz[3*i+2]);
    }

    return native_c9::Grid(points);
}


// --------------------------------------------------
// 2. Exchange matrix coefficients between ranks
// --------------------------------------------------

inline std::vector<Entry> exchange_entries(
    const std::vector<std::vector<Entry>> &send,
    MPI_Comm comm)
{
    const int np =
        Utilities::MPI::n_mpi_processes(comm);

    std::vector<int> sc(np), rc(np);
    std::vector<int> sd(np), rd(np);

    size_t total_send = 0;

    for (int p=0; p<np; ++p)
    {
        const size_t bytes =
            send[p].size()*sizeof(Entry);

        AssertThrow(
            total_send+bytes <=
                size_t(std::numeric_limits<int>::max()),
            ExcMessage("MPI send buffer too large"));

        sc[p] = static_cast<int>(bytes);
        sd[p] = static_cast<int>(total_send);
        total_send += bytes;
    }

    MPI_Alltoall(
        sc.data(), 1, MPI_INT,
        rc.data(), 1, MPI_INT, comm);

    size_t total_recv = 0;

    for (int p=0; p<np; ++p)
    {
        AssertThrow(
            total_recv+rc[p] <=
                size_t(std::numeric_limits<int>::max()),
            ExcMessage("MPI receive buffer too large"));

        rd[p] = static_cast<int>(total_recv);
        total_recv += rc[p];
    }

    std::vector<char> sb(total_send);

    for (int p=0; p<np; ++p)
        if (sc[p]>0)
            std::memcpy(
                sb.data()+sd[p],
                send[p].data(), sc[p]);

    AssertThrow(
        total_recv%sizeof(Entry)==0,
        ExcMessage("Invalid receive buffer size"));

    std::vector<Entry> received(
        total_recv/sizeof(Entry));

    MPI_Alltoallv(
        sb.data(), sc.data(), sd.data(), MPI_BYTE,
        received.data(), rc.data(), rd.data(),
        MPI_BYTE, comm);

    return received;
}


// --------------------------------------------------
// 3. Native distributed learned operator
// --------------------------------------------------

class DistributedLearnedBuilder
{
    static constexpr int H = 36;
    static constexpr int C = 32;
    static constexpr int K = 1089;

    Ort::Env env;
    Ort::SessionOptions opts;
    Ort::Session session;

public:

    explicit DistributedLearnedBuilder(
        const char *path)
        : env(ORT_LOGGING_LEVEL_WARNING, "MPI-C9"),
          session(nullptr)
    {
        opts.SetIntraOpNumThreads(1);
        opts.SetInterOpNumThreads(1);

        session = Ort::Session(env, path, opts);
    }

    void build(
        const Matrix &A,
        const DoFHandler<2,3> &dh,
        const Mapping<2,3> &mapping,
        const IndexSet &owned,
        const unsigned level,
        MPI_Comm comm,
        Matrix &B)
    {
        const unsigned rank =
            Utilities::MPI::this_mpi_process(comm);

        const unsigned np =
            Utilities::MPI::n_mpi_processes(comm);

        MPI_Barrier(comm);
        const double start = MPI_Wtime();

        const Index n = A.m();

        const auto g =
            build_grid(dh, mapping, owned, level, comm);

        AssertThrow(
            n==g.M.size() && A.n()==n,
            ExcMessage("Matrix/grid mismatch"));

        // ------------------------------------------
        // Global auxiliary data
        // ------------------------------------------

        std::vector<double> dinv(n, 0.0);
        std::vector<float> features(9*n, 0.0f);
        std::vector<int> owner(n, 0);

        DynamicSparsityPattern dsp(n,n,owned);

        for (const auto i : owned)
        {
            const double d = A.diag_element(i);

            AssertThrow(
                std::isfinite(d) && d>0,
                ExcMessage("Invalid diagonal"));

            dinv[i] = 1.0/d;
            owner[i] = rank+1;

            features[9*i] = 1.0f;

            int c = 1;

            for (int dy=-1; dy<=1; ++dy)
                for (int dx=-1; dx<=1; ++dx)
                    if (dy || dx)
                    {
                        const auto j =
                            g.at(g.gy[i]+dy,
                                 g.gx[i]+dx);

                        features[9*i+c++] =
                            static_cast<float>(
                                A.el(i,j)/d);
                    }

            for (auto e=A.begin(i);
                 e!=A.end(i); ++e)
            {
                if (e->value()==0)
                    continue;

                const auto j = e->column();

                const int dx =
                    std::abs(g.gx[i]-g.gx[j]);

                const int dy =
                    std::abs(g.gy[i]-g.gy[j]);

                const int side = g.side;

                AssertThrow(
                    std::min(dx,side-dx)<=1 &&
                    std::min(dy,side-dy)<=1,
                    ExcMessage("Nonlocal FEM stencil"));
            }

            for (int dy=-2; dy<=2; ++dy)
                for (int dx=-2; dx<=2; ++dx)
                    dsp.add(
                        i,
                        g.at(g.gy[i]+dy,
                             g.gx[i]+dx));
        }

        MPI_Allreduce(
            MPI_IN_PLACE, dinv.data(),
            dinv.size(), MPI_DOUBLE, MPI_SUM, comm);

        MPI_Allreduce(
            MPI_IN_PLACE, features.data(),
            features.size(), MPI_FLOAT, MPI_SUM, comm);

        MPI_Allreduce(
            MPI_IN_PLACE, owner.data(),
            owner.size(), MPI_INT, MPI_SUM, comm);

        for (Index i=0; i<n; ++i)
        {
            AssertThrow(
                owner[i]>=1 && owner[i]<=int(np),
                ExcMessage("Invalid row owner"));

            --owner[i];
        }

        B.reinit(owned,owned,dsp,comm);

        const double preparation =
            MPI_Wtime()-start;

        // ------------------------------------------
        // ONNX tensors
        // ------------------------------------------

        auto mem = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);

        std::vector<float> r(H*H);
        std::vector<float> T(C*C*K);
        std::vector<float> S(9*H*H);

        std::array<int64_t,3> rs{{1,H,H}};
        std::array<int64_t,3> ss{{9,H,H}};
        std::array<int64_t,2> ts{{C*C,K}};

        auto infer = [&]()
        {
            std::vector<Ort::Value> in;

            in.emplace_back(
                Ort::Value::CreateTensor<float>(
                    mem,r.data(),r.size(),
                    rs.data(),rs.size()));

            in.emplace_back(
                Ort::Value::CreateTensor<float>(
                    mem,T.data(),T.size(),
                    ts.data(),ts.size()));

            in.emplace_back(
                Ort::Value::CreateTensor<float>(
                    mem,S.data(),S.size(),
                    ss.data(),ss.size()));

            const char *names[] = {
                "residual","trunk","stencil"};

            const char *outputs[] = {
                "correction"};

            auto result = session.Run(
                Ort::RunOptions{nullptr},
                names,in.data(),in.size(),
                outputs,1);

            AssertThrow(
                result[0].GetTensorTypeAndShapeInfo()
                    .GetElementCount()==C*C,
                ExcMessage("Unexpected ONNX output size"));

            const float *p =
                result[0].GetTensorData<float>();

            return std::vector<float>(p,p+C*C);
        };

        // ------------------------------------------
        // Parallel patch reconstruction
        // ------------------------------------------

        const double probe_start = MPI_Wtime();

        std::vector<std::vector<Entry>> send(np);

        unsigned local_patches = 0;
        unsigned q = 0;

        for (int py=0; py<int(g.side); py+=C)
            for (int px=0; px<int(g.side); px+=C, ++q)
            {
                if (q%np != rank)
                    continue;

                ++local_patches;

                // C9-D stencil channels

                for (int y=0; y<H; ++y)
                    for (int x=0; x<H; ++x)
                    {
                        const auto j =
                            g.at(py+y-2,px+x-2);

                        for (int c=0; c<9; ++c)
                            S[c*H*H+y*H+x] =
                                features[9*j+c];
                    }

                // Fourier trunk

                for (int y=0; y<C; ++y)
                    for (int x=0; x<C; ++x)
                    {
                        const auto i =
                            g.at(py+y,px+x);

                        size_t k = (y*C+x)*K;

                        T[k++] = 1.0f;

                        for (int a=-16; a<=16; ++a)
                            for (int b=-16; b<=16; ++b)
                                if (a>0 || (a==0 && b>0))
                                {
                                    const double phase =
                                        a*g.xi[i]+b*g.eta[i];

                                    T[k++] = std::cos(phase);
                                    T[k++] = std::sin(phase);
                                }
                    }

                // 25-color probing

                for (int cy=0; cy<5; ++cy)
                    for (int cx=0; cx<5; ++cx)
                    {
                        for (int y=0; y<H; ++y)
                            for (int x=0; x<H; ++x)
                                r[y*H+x] =
                                    (y%5==cy && x%5==cx)
                                    ? 1.0f : 0.0f;

                        const auto out = infer();

                        for (int y=0; y<C; ++y)
                            for (int x=0; x<C; ++x)
                            {
                                const int hy =
                                    y+(cy-y%5+5)%5;

                                const int hx =
                                    x+(cx-x%5+5)%5;

                                const auto i =
                                    g.at(py+y,px+x);

                                const auto j =
                                    g.at(py+hy-2,px+hx-2);

                                const double value =
                                    double(out[y*C+x])
                                    *dinv[j];

                                AssertThrow(
                                    std::isfinite(value),
                                    ExcMessage(
                                        "Nonfinite coefficient"));

                                if (owner[i]==int(rank))
                                    B.set(i,j,value);
                                else
                                    send[owner[i]].push_back(
                                        {i,j,value});
                            }
                    }
            }

        const double probing =
            MPI_Wtime()-probe_start;

        // ------------------------------------------
        // Send coefficients to native row owners
        // ------------------------------------------

        const double exchange_start = MPI_Wtime();

        auto received = exchange_entries(send,comm);

        for (const auto &e : received)
        {
            AssertThrow(
                owned.is_element(e.row),
                ExcMessage("Received non-owned row"));

            B.set(e.row,e.col,e.value);
        }

        B.compress(VectorOperation::insert);

        const double exchange =
            MPI_Wtime()-exchange_start;

        const unsigned patches =
            Utilities::MPI::sum(local_patches,comm);

        const auto nnz = B.n_nonzero_elements();

        AssertThrow(
            patches==n/(C*C),
            ExcMessage("Incorrect patch count"));

        AssertThrow(
            nnz==25*n,
            ExcMessage("Incorrect learned matrix size"));

        const double prep_max =
            Utilities::MPI::max(preparation,comm);

        const double probe_max =
            Utilities::MPI::max(probing,comm);

        const double exchange_max =
            Utilities::MPI::max(exchange,comm);

        const double total_max =
            Utilities::MPI::max(
                MPI_Wtime()-start,comm);

        if (rank==0)
        {
            std::cout << std::setprecision(12)
                << "\nLearned operator L" << level
                << "\nGlobal DoFs: " << n
                << "\nGrid side: " << g.side
                << "\nPatches: " << patches
                << "\nStored entries: " << nnz
                << "\nONNX probing calls: "
                << 25*patches
                << "\nPreparation seconds: "
                << prep_max
                << "\nProbing seconds: "
                << probe_max
                << "\nExchange seconds: "
                << exchange_max
                << "\nLearned construction seconds: "
                << total_max
                << std::endl;
        }
    }
};

}
