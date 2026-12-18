//
// Created by peter on 2026-12-18.
//

#ifndef FCCUDALIB_CLIQUECOUNT_CUH
#define FCCUDALIB_CLIQUECOUNT_CUH


#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <pameas.h>
#include <vector>
#include <ameas.h>
#include "library.cuh"

constexpr int MAX_V = 1024;
// WORDS already defined in library.cuh
// constexpr int WORDS = MAX_V / 32; // 32 words = 1024 bits (1 word per warp lane)
constexpr int MAX_K = 64;         // Maximum supported clique size n
constexpr int WARPS_PER_BLOCK = 4;
constexpr int BLOCK_SIZE = WARPS_PER_BLOCK * 32;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

struct Edge {
    int u;
    int v;
};

__device__ __forceinline__ int warp_popcount(uint32_t word);

__device__ __forceinline__ uint32_t greater_than_mask(int v, int lane);

__global__ void count_n_cliques_kernel(
    const uint32_t* __restrict__ adj,
    const Edge* __restrict__ edges,
    int num_edges,
    int target_k,
    int* __restrict__ global_edge_idx,
    unsigned long long* __restrict__ global_count);

uint64_t count_n_cliques_gpu(int V, const std::vector<uint32_t>& h_adj, int n);

template <typename T>
std::vector<uint32_t> pack_adj_matrix_flat(const T* mat, int V) {
    if (V > MAX_V) {
        throw std::invalid_argument("Vertex count exceeds MAX_V (1024)");
    }

    std::vector<uint32_t> h_adj(MAX_V * WORDS, 0u);

    for (int u = 0; u < V; ++u) {
        const T* row = mat + sizeof(T) * u * V;
        // const T* row = mat + static_cast<size_t>(u) * V;
        for (int v = 0; v < V; ++v) {
            if (u != v && row[v] != 0) {
                h_adj[u * WORDS + (v >> 5)] |= (1u << (v & 31));
            }
        }
    }
    return h_adj;
}


class CUDAncliquecounttally : public tally
{
public:
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        auto g = ns->g;
        int V = g->dim;
        int n = ps[0].v.iv;

        auto h_adj = pack_adj_matrix_flat<bool>(g->adjacencymatrix, V);

        uint64_t total = count_n_cliques_gpu(V, h_adj, n);
        auto res = (LONGINT)total; // static_cast<unsigned long long>(total);
        return res;
    }
    LONGINT takemeas( const int idx, const params& ps )  override {
        return takemeas((*rec->nsptrs)[idx],ps);
    }
    CUDAncliquecounttally(mrecords* recin) : tally(recin,"CUDAncliquecountt","k-clique count on CUDA")
    {
        valms p1 {};
        p1.t = mtdiscrete;
        nps.push_back(std::pair{"n",p1});
        bindnamedparams();

    }
};


#endif //FCCUDALIB_CLIQUECOUNT_CUH
