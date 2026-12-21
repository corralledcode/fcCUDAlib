//
// Created by peter on 2026-12-18.
//

#include "cliquecount.cuh"

#include <cuda_runtime.h>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <stdexcept>
#include "library.cuh"

__device__ __forceinline__ int warp_popcount(uint32_t word) {
    int c = __popc(word);
    for (int offset = 16; offset > 0; offset >>= 1) {
        c += __shfl_down_sync(0xFFFFFFFFu, c, offset);
    }
    return __shfl_sync(0xFFFFFFFFu, c, 0);
}

__device__ __forceinline__ uint32_t greater_than_mask(int v, int lane) {
    int v_word = v >> 5;
    int v_bit = v & 31;
    if (lane < v_word) return 0u;
    if (lane > v_word) return 0xFFFFFFFFu;
    return (v_bit == 31) ? 0u : (~0u << (v_bit + 1));
}

__global__ void count_n_cliques_kernel(
    const uint32_t* __restrict__ adj,
    const Edge* __restrict__ edges,
    int num_edges,
    int target_k,
    int* __restrict__ global_edge_idx,
    unsigned long long* __restrict__ global_count)
{
    // 4 warps * 64 depth * 128 bytes = 32 KB static shared memory per block
    __shared__ uint32_t stack[WARPS_PER_BLOCK][MAX_K][WORDS];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    unsigned long long local_count = 0;

    while (true) {
        int e_idx = 0;
        if (lane == 0) {
            e_idx = atomicAdd(global_edge_idx, 1);
        }
        e_idx = __shfl_sync(0xFFFFFFFFu, e_idx, 0);
        if (e_idx >= num_edges) break;

        int u = edges[e_idx].u;
        int v = edges[e_idx].v; // Guaranteed u < v

        // Initial candidates: neighbors w > v connected to both u and v
        uint32_t p_word = adj[u * WORDS + lane] &
                          adj[v * WORDS + lane] &
                          greater_than_mask(v, lane);

        if (target_k == 3) {
            local_count += static_cast<unsigned long long>(warp_popcount(p_word));
            continue;
        }

        stack[warp_id][2][lane] = p_word;
        int depth = 2;

        while (depth >= 2) {
            uint32_t cur_word = stack[warp_id][depth][lane];

            // Shortcut at depth == k - 1: every remaining candidate forms a k-clique
            if (depth == target_k - 1) {
                local_count += static_cast<unsigned long long>(warp_popcount(cur_word));
                depth--;
                continue;
            }

            // Prune if fewer candidates remain than vertices needed to reach target_k
            int rem = warp_popcount(cur_word);
            if (rem < (target_k - depth)) {
                depth--;
                continue;
            }

            // Extract smallest vertex w from cur_word across the 32 lanes
            unsigned active = __ballot_sync(0xFFFFFFFFu, cur_word != 0u);
            if (active == 0u) {
                depth--;
                continue;
            }

            int first_lane = __ffs(active) - 1;
            uint32_t target_word = __shfl_sync(0xFFFFFFFFu, cur_word, first_lane);
            int bit = __ffs(target_word) - 1;
            int w = (first_lane << 5) + bit;

            // Remove w from stack[warp_id][depth] so remaining bits are all > w
            if (lane == first_lane) {
                stack[warp_id][depth][lane] = cur_word & (cur_word - 1u);
            }
            __syncwarp();

            // Intersect remaining candidates (all > w) with neighbors of w
            uint32_t next_word = stack[warp_id][depth][lane] & adj[w * WORDS + lane];
            stack[warp_id][depth + 1][lane] = next_word;
            depth++;
        }
    }

    if (lane == 0 && local_count > 0) {
        atomicAdd(global_count, local_count);
    }
}

uint64_t count_n_cliques_gpu(int V, const std::vector<uint32_t>& h_adj, int n) {
    if (n <= 0 || n > V || V > MAX_V || n > MAX_K) return 0;
    if (n == 1) return static_cast<uint64_t>(V);

    // Collect all edges (u, v) with u < v
    std::vector<Edge> h_edges;
    for (int u = 0; u < V; ++u) {
        for (int w = 0; w < WORDS; ++w) {
            uint32_t bits = h_adj[u * WORDS + w];
            while (bits) {
                int b = std::countr_zero(bits);
                int v = (w << 5) + b;
                if (u < v && v < V) {
                    h_edges.push_back({u, v});
                }
                bits &= (bits - 1u);
            }
        }
    }

    int num_edges = static_cast<int>(h_edges.size());
    if (n == 2) return static_cast<uint64_t>(num_edges);
    if (num_edges == 0) return 0;

    uint32_t* d_adj = nullptr;
    Edge* d_edges = nullptr;
    int* d_edge_idx = nullptr;
    unsigned long long* d_count = nullptr;

    CUDA_CHECK(cudaMalloc(&d_adj, h_adj.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_edges, num_edges * sizeof(Edge)));
    CUDA_CHECK(cudaMalloc(&d_edge_idx, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_count, sizeof(unsigned long long)));

    CUDA_CHECK(cudaMemcpy(d_adj, h_adj.data(), h_adj.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_edges, h_edges.data(), num_edges * sizeof(Edge),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_edge_idx, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_count, 0, sizeof(unsigned long long)));

    int device = 0;
    int num_sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device));

    int grid_size = num_sms * 8;
    count_n_cliques_kernel<<<grid_size, BLOCK_SIZE>>>(
        d_adj, d_edges, num_edges, n, d_edge_idx, d_count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    unsigned long long h_count = 0;
    CUDA_CHECK(cudaMemcpy(&h_count, d_count, sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost));

    cudaFree(d_adj);
    cudaFree(d_edges);
    cudaFree(d_edge_idx);
    cudaFree(d_count);

    return static_cast<uint64_t>(h_count);
}
