//
// Created by peter on 2026-12-18.
//

#ifndef FCCUDALIB_SHORTESTPATH_CUH
#define FCCUDALIB_SHORTESTPATH_CUH

#include <ameas.h>
#include "PluginAPI.h"

#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cstdint>
#include <random>

#define WORDS 32       // 32 * 32 = 1024 bits (supports up to V = 1024)
#define INF 100000000

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at line " << __LINE__ << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// One warp (32 threads) computes all shortest paths from source = blockIdx.x
__global__ void bit_parallel_apsp_kernel(
    int V,
    const uint32_t* __restrict__ adj_bits, // [V][32] row-major bitset adjacency
    int* __restrict__ dist_matrix);         // [V][V] output distances

void apsp_unweighted_cuda(int V, const std::vector<uint8_t>& adj_matrix, std::vector<int>& dist_out);


class CUDAallpairsshortestpathtuple : public set
{
public:
    setitr* takemeas(neighborstype* ns, const params& ps) override
    {
        auto V = ns->dim;
        std::vector<uint8_t> adj(V * V, 0);

        for (int i = 0; i < V; ++i) {
            for (int j = 0; j < V; ++j) {
                adj[i * V + j] = ns->g->adjacencymatrix[i * V + j];
            }
        }

        std::vector<int> dist;
        apsp_unweighted_cuda(V, adj, dist);

        std::vector<valms> outmatrix {};
        for (int i = 0; i < V; ++i)
        {
            std::vector<valms> rowvector {};
            for (auto j = 0; j < V; ++j)
            {
                valms v;
                v.t = mtdiscrete;
                v.v.iv = dist[i*V + j];
                rowvector.push_back(v);
            }
            valms u;
            u.t = mttuple;
            u.seti = new setitrmodeone(rowvector);
            outmatrix.push_back(u);
        }
        auto res = new setitrmodeone(outmatrix);
        return res;
    }
    setitr* takemeas( const int idx, const params& ps )  override {
        return takemeas((*rec->nsptrs)[idx],ps);
    }
    CUDAallpairsshortestpathtuple(mrecords* recin) : set(recin,"CUDAallpairsshortestpathp","Matrix of all pairs shortest path") {}
};



#endif //FCCUDALIB_SHORTESTPATH_CUH
