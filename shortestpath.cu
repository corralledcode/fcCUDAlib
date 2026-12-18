//
// Created by peter on 2026-12-18.
//

#include "shortestpath.cuh"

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
    int* __restrict__ dist_matrix)         // [V][V] output distances
{
    int src = blockIdx.x;
    int lane = threadIdx.x; // 0..31: each thread owns one 32-bit word of the 1024-bit state

    // Initialize distances for this source row to INF
    for (int col = lane; col < V; col += 32) {
        dist_matrix[src * V + col] = INF;
    }

    // Bitsets distributed across the 32 warp lanes
    uint32_t visited = 0;
    uint32_t frontier = 0;

    if (lane == (src >> 5)) {
        uint32_t bit = 1u << (src & 31);
        visited = bit;
        frontier = bit;
        dist_matrix[src * V + src] = 0;
    }

    int depth = 0;

    // Loop while any lane in the warp has active frontier bits
    while (__any_sync(0xffffffff, frontier != 0)) {
        depth++;
        uint32_t next_frontier = 0;

        // Iterate over all 32 words of the current frontier
        for (int w = 0; w < WORDS; ++w) {
            // Broadcast word 'w' from lane 'w' to all threads in the warp
            uint32_t f_word = __shfl_sync(0xffffffff, frontier, w);

            // Extract set bits one by one using __ffs (Find First Set, 1-indexed)
            while (f_word != 0) {
                int bit_pos = __ffs(f_word) - 1;
                int u = (w << 5) + bit_pos;

                // Union u's neighbors for this lane's word slice
                next_frontier |= adj_bits[u * WORDS + lane];

                // Clear lowest set bit
                f_word &= (f_word - 1);
            }
        }

        // Keep only newly discovered vertices
        next_frontier &= ~visited;
        visited |= next_frontier;
        frontier = next_frontier;

        // Write distances for all newly discovered vertices in this lane's word
        uint32_t temp = next_frontier;
        while (temp != 0) {
            int bit_pos = __ffs(temp) - 1;
            int v = (lane << 5) + bit_pos;
            if (v < V) {
                dist_matrix[src * V + v] = depth;
            }
            temp &= (temp - 1);
        }
    }
}

void apsp_unweighted_cuda(int V, const std::vector<uint8_t>& adj_matrix, std::vector<int>& dist_out) {
    // Pack V x V boolean/byte adjacency matrix into V x 32 uint32_t bitsets
    std::vector<uint32_t> h_adj_bits(V * WORDS, 0);
    for (int i = 0; i < V; ++i) {
        for (int j = 0; j < V; ++j) {
            if (i != j && adj_matrix[i * V + j]) {
                h_adj_bits[i * WORDS + (j >> 5)] |= (1u << (j & 31));
            }
        }
    }

    uint32_t* d_adj_bits;
    int* d_dist;
    size_t adj_bytes = V * WORDS * sizeof(uint32_t);
    size_t dist_bytes = V * V * sizeof(int);

    CUDA_CHECK(cudaMalloc(&d_adj_bits, adj_bytes));
    CUDA_CHECK(cudaMalloc(&d_dist, dist_bytes));
    CUDA_CHECK(cudaMemcpy(d_adj_bits, h_adj_bits.data(), adj_bytes, cudaMemcpyHostToDevice));

    // Launch V warps (one 32-thread block per source vertex)
    bit_parallel_apsp_kernel<<<V, 32>>>(V, d_adj_bits, d_dist);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    dist_out.resize(V * V);
    CUDA_CHECK(cudaMemcpy(dist_out.data(), d_dist, dist_bytes, cudaMemcpyDeviceToHost));

    cudaFree(d_adj_bits);
    cudaFree(d_dist);
}

