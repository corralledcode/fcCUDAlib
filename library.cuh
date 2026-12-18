#ifndef FCCUDALIB_LIBRARY_CUH
#define FCCUDALIB_LIBRARY_CUH


#include <vector>
#include <graphs.h>
#include <stdexcept>
#include <ameas.h>


#include "PluginAPI.h"


// Assumes N <= 1024 (32 words of uint32_t per bitset, 1 word per warp lane)
constexpr int WORDS = 32;

__device__ int warp_popc(uint32_t word);

__device__ int warp_first_set_bit(uint32_t word);
__global__ void max_clique_kernel(
    const uint32_t* __restrict__ adj_matrix, // N * WORDS
    const uint32_t* __restrict__ init_P,     // num_tasks * WORDS
    const int* __restrict__ init_sizes,      // num_tasks
    int num_tasks,
    int* __restrict__ next_task_idx,
    int* __restrict__ global_max
);

struct CudaCliqueInput {
    std::vector<uint32_t> adj_matrix; // Size: N * WORDS
    std::vector<uint32_t> init_P;     // Size: num_tasks * WORDS
    std::vector<int> init_sizes;      // Size: num_tasks
    int num_tasks = 0;
};

// Converts a standard N x N adjacency matrix (0/1 or bool) into the bit-packed format.
// Optional: sort_by_degree = true reorders vertices by non-increasing degree to speed up pruning.
template <typename Matrix2D>
CudaCliqueInput prepare_clique_inputs(const Matrix2D& raw_adj, int N, bool sort_by_degree = true);

int solve_max_clique_gpu(const std::vector<std::vector<int>>& raw_adj);


class CUDAomegat : public tally
{
public:
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        auto g = ns->g;
        std::vector<std::vector<int>> matrix(g->dim, std::vector<int>(g->dim, 0));
        for (int i = 0; i < g->dim; ++i)
        {
            for (int j = 0; j < g->dim; ++j)
                matrix[i][j] = g->adjacencymatrix[i*g->dim + j];
        }
        auto cudaCliqueInput = prepare_clique_inputs(matrix, ns->g->dim);
        auto res = solve_max_clique_gpu(matrix);
        return res;
    }
    LONGINT takemeas( const int idx, const params& ps )  override {
        return takemeas((*rec->nsptrs)[idx],ps);
    }
    CUDAomegat(mrecords* recin) : tally(recin,"CUDAomegat","Clique number on CUDA") {}
};

#endif //FCCUDALIB_LIBRARY_CUH
