#pragma once
#include "structured_mapping.h"
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <memory>
#include <unordered_map>
#include <cmath>
#include <iostream>

namespace native_c9 {
class BlockJacobi {
 struct Block { std::vector<Index> ids; dealii::FullMatrix<double> inverse; Block():ids(1024),inverse(1024,1024){} };
 std::vector<std::unique_ptr<Block>> blocks;
public:
 void build(const dealii::SparseMatrix<double>& A,const Grid& g) {
  for(unsigned py=0;py<g.side;py+=32) for(unsigned px=0;px<g.side;px+=32) {
   auto b=std::make_unique<Block>();
   for(unsigned y=0;y<32;++y) for(unsigned x=0;x<32;++x) b->ids[y*32+x]=g.at(py+y,px+x);
   for(unsigned i=0;i<1024;++i) for(unsigned j=0;j<1024;++j) b->inverse(i,j)=A.el(b->ids[i],b->ids[j]);
   b->inverse.gauss_jordan(); blocks.push_back(std::move(b));
  }
 }
 void vmult(dealii::Vector<double>& dst,const dealii::Vector<double>& src) const {
  dealii::Vector<double> r(1024),d(1024);
  for(const auto& b:blocks) {for(unsigned i=0;i<1024;++i) r[i]=src[b->ids[i]]; b->inverse.vmult(d,r); for(unsigned i=0;i<1024;++i) dst[b->ids[i]]=d[i];}
 }
 size_t memory_consumption() const {size_t n=sizeof(*this)+blocks.capacity()*sizeof(std::unique_ptr<Block>); for(const auto& b:blocks) n+=sizeof(Block)+b->ids.capacity()*sizeof(Index)+b->inverse.memory_consumption()-sizeof(b->inverse); return n;}
};

// Sparse local blocks with reusable UMFPACK factorizations. The geometry
// partition and ordering intentionally match BlockJacobi exactly.

class BlockJacobiLU {
    static constexpr unsigned m = 1024;

    struct Block {
        std::vector<Index> ids;

        dealii::SparsityPattern pattern;
        dealii::SparseMatrix<double> matrix;
        dealii::SparseDirectUMFPACK factor;

        Block() : ids(m) {}
    };

    std::vector<std::unique_ptr<Block>> blocks;
    size_t local_matrix_bytes = 0;

public:

    void build(
        const dealii::SparseMatrix<double>& A,
        const Grid& g)
    {
        blocks.clear();
        local_matrix_bytes = 0;

        for (unsigned py = 0; py < g.side; py += 32)
        for (unsigned px = 0; px < g.side; px += 32)
        {
            auto b = std::make_unique<Block>();

            // Identical partition to explicit Block Jacobi.
            for (unsigned y = 0; y < 32; ++y)
                for (unsigned x = 0; x < 32; ++x)
                    b->ids[y*32+x] = g.at(py+y,px+x);

            // Global-to-local DoF mapping.
            std::unordered_map<Index,unsigned> local;
            local.reserve(m);

            for (unsigned i = 0; i < m; ++i)
                local.emplace(b->ids[i],i);

            // Extract the sparsity pattern of A_qq.
            dealii::DynamicSparsityPattern dsp(m,m);

            for (unsigned i = 0; i < m; ++i)
                for (auto e = A.begin(b->ids[i]);
                          e != A.end(b->ids[i]); ++e)
                {
                    const auto it = local.find(e->column());

                    if (it != local.end())
                        dsp.add(i,it->second);
                }

            b->pattern.copy_from(dsp);
            b->matrix.reinit(b->pattern);

            // Extract numerical entries of A_qq.
            for (unsigned i = 0; i < m; ++i)
                for (auto e = A.begin(b->ids[i]);
                          e != A.end(b->ids[i]); ++e)
                {
                    const auto it = local.find(e->column());

                    if (it != local.end())
                        b->matrix.set(
                            i,it->second,e->value());
                }

            // Sparse direct factorization.
            b->factor.initialize(b->matrix);

            local_matrix_bytes +=
                b->matrix.memory_consumption()
                + b->pattern.memory_consumption();

            blocks.push_back(std::move(b));
        }

        std::cout << "LU patches: "
                  << blocks.size() << std::endl;
    }

    void vmult(
        dealii::Vector<double>& dst,
        const dealii::Vector<double>& src) const
    {
        dealii::Vector<double> r(m), d(m);

        for (const auto& b : blocks)
        {
            // Gather.
            for (unsigned i = 0; i < m; ++i)
                r[i] = src[b->ids[i]];

            // Solve A_qq d = r.
            b->factor.vmult(d,r);

            // Scatter.
            for (unsigned i = 0; i < m; ++i)
                dst[b->ids[i]] = d[i];
        }
    }

    size_t matrix_memory_consumption() const
    {
        return local_matrix_bytes;
    }
};

}
