#include "library.cuh"
//
// Created by peter on 2026-12-17.
//

#include <vector>
#include <cstdint>
#include <numeric>
#include <algorithm>
#include <graphs.h>
#include <pameas.h>
#include <stdexcept>

#include "PluginAPI.h"
#include <cmath>
#include <ameas.h>

#include <cuda_runtime.h>
#include <cstdint>

#include "cliquecount.cuh"
#include "cudameas.cu"
#include "metrics.cuh"
#include "shortestpath.cuh"


__device__ int warp_popc(uint32_t word) {
    int count = __popc(word);
    for (int offset = 16; offset > 0; offset >>= 1) {
        count += __shfl_down_sync(0xffffffff, count, offset);
    }
    return __shfl_sync(0xffffffff, count, 0);
}

__device__ int warp_first_set_bit(uint32_t word) {
    int lane = threadIdx.x & 31;
    unsigned mask = __ballot_sync(0xffffffff, word != 0);
    if (mask == 0) return -1;
    int first_lane = __ffs(mask) - 1;
    uint32_t target_word = __shfl_sync(0xffffffff, word, first_lane);
    return first_lane * 32 + (__ffs(target_word) - 1);
}

__global__ void max_clique_kernel(
    const uint32_t* __restrict__ adj_matrix, // N * WORDS
    const uint32_t* __restrict__ init_P,     // num_tasks * WORDS
    const int* __restrict__ init_sizes,      // num_tasks
    int num_tasks,
    int* __restrict__ next_task_idx,
    int* __restrict__ global_max
) {
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    // Explicit DFS stack in shared memory per warp (max depth 64 shown here)
    __shared__ uint32_t stack_P[4][64][WORDS]; // Assuming 8 warps per block
    __shared__ int stack_size[4][64];

    while (true) {
        int task_id = 0;
        if (lane == 0) {
            task_id = atomicAdd(next_task_idx, 1);
        }
        task_id = __shfl_sync(0xffffffff, task_id, 0);
        if (task_id >= num_tasks) break;

        // Load initial subproblem into depth 0
        int depth = 0;
        stack_P[warp_id][0][lane] = init_P[task_id * WORDS + lane];
        stack_size[warp_id][0] = init_sizes[task_id];

        while (depth >= 0) {
            uint32_t P_word = stack_P[warp_id][depth][lane];
            int c_size = stack_size[warp_id][depth];
            int remaining = warp_popc(P_word);

            // Simple cardinality bound (replace with greedy coloring for dense graphs)
            if (c_size + remaining <= atomicAdd(global_max, 0)) {
                depth--;
                continue;
            }

            int v = warp_first_set_bit(P_word);
            if (v == -1) {
                if (lane == 0) atomicMax(global_max, c_size);
                depth--;
                continue;
            }

            // Remove v from current level's P (backtrack state)
            if (lane == (v >> 5)) {
                stack_P[warp_id][depth][lane] &= ~(1u << (v & 31));
            }

            // Branch: intersect P with neighbors of v and push to depth + 1
            uint32_t next_P_word = P_word & adj_matrix[v * WORDS + lane];
            depth++;
            stack_P[warp_id][depth][lane] = next_P_word;
            stack_size[warp_id][depth] = c_size + 1;
        }
    }
}



// Converts a standard N x N adjacency matrix (0/1 or bool) into the bit-packed format.
// Optional: sort_by_degree = true reorders vertices by non-increasing degree to speed up pruning.
template <typename Matrix2D>
CudaCliqueInput prepare_clique_inputs(const Matrix2D& raw_adj, int N, bool sort_by_degree) {
    if (N > WORDS * 32) {
        throw std::invalid_argument("N exceeds maximum bitset capacity (1024 vertices).");
    }

    // 1. Determine vertex ordering (non-increasing degree improves branch-and-bound pruning)
    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);

    if (sort_by_degree) {
        std::vector<int> deg(N, 0);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (i != j && raw_adj[i][j]) deg[i]++;
            }
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return deg[a] > deg[b];
        });
    }

    CudaCliqueInput out;
    out.adj_matrix.assign(N * WORDS, 0u);

    // 2. Pack rows into 32-bit unsigned integers (zeroing diagonal self-loops)
    for (int u = 0; u < N; ++u) {
        int orig_u = order[u];
        for (int v = 0; v < N; ++v) {
            if (u == v) continue; // Ensure diagonal is 0 so v is never in its own candidate set
            int orig_v = order[v];
            if (raw_adj[orig_u][orig_v]) {
                int word_idx = v >> 5;        // v / 32
                int bit_pos  = v & 31;        // v % 32
                out.adj_matrix[u * WORDS + word_idx] |= (1u << bit_pos);
            }
        }
    }

    // 3. Build initial subproblem queue (1 task per vertex v, considering only neighbors > v)
    // Restricting candidates to u > v prevents duplicate permutations of the same clique.
    for (int v = 0; v < N; ++v) {
        std::vector<uint32_t> p_row(WORDS, 0u);
        bool has_candidates = false;

        for (int u = v + 1; u < N; ++u) {
            int word_idx = u >> 5;
            uint32_t bit_mask = (1u << (u & 31));
            if (out.adj_matrix[v * WORDS + word_idx] & bit_mask) {
                p_row[word_idx] |= bit_mask;
                has_candidates = true;
            }
        }

        // Only enqueue tasks that can potentially form a clique of size >= 2
        if (has_candidates) {
            out.init_P.insert(out.init_P.end(), p_row.begin(), p_row.end());
            out.init_sizes.push_back(1); // Current clique already contains vertex v
            out.num_tasks++;
        }
    }

    return out;
}

int solve_max_clique_gpu(const std::vector<std::vector<int>>& raw_adj) {
    int N = static_cast<int>(raw_adj.size());
    if (N == 0) return 0;

    CudaCliqueInput host_in = prepare_clique_inputs(raw_adj, N, true);
    if (host_in.num_tasks == 0) return 1; // Graph has vertices but no edges

    uint32_t *d_adj = nullptr, *d_init_P = nullptr;
    int *d_init_sizes = nullptr, *d_next_task = nullptr, *d_global_max = nullptr;

    int initial_max = 1; // At least 1 vertex exists
    int zero = 0;

    cudaMalloc(&d_adj, host_in.adj_matrix.size() * sizeof(uint32_t));
    cudaMalloc(&d_init_P, host_in.init_P.size() * sizeof(uint32_t));
    cudaMalloc(&d_init_sizes, host_in.init_sizes.size() * sizeof(int));
    cudaMalloc(&d_next_task, sizeof(int));
    cudaMalloc(&d_global_max, sizeof(int));

    cudaMemcpy(d_adj, host_in.adj_matrix.data(), host_in.adj_matrix.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_init_P, host_in.init_P.data(), host_in.init_P.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_init_sizes, host_in.init_sizes.data(), host_in.init_sizes.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_next_task, &zero, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_global_max, &initial_max, sizeof(int), cudaMemcpyHostToDevice);

    // Launch e.g. 128 blocks of 256 threads (8 warps per block)
    max_clique_kernel<<<256, 128>>>(
        d_adj, d_init_P, d_init_sizes, host_in.num_tasks, d_next_task, d_global_max
    );
    cudaDeviceSynchronize();

    int result = 1;
    cudaMemcpy(&result, d_global_max, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_adj);
    cudaFree(d_init_P);
    cudaFree(d_init_sizes);
    cudaFree(d_next_task);
    cudaFree(d_global_max);

    return result;
}

PLUGIN_EXPORT
void register_plugin(PameasContext& ctx) {
    ctx.tallyFactory.registerClass<CUDAomegat>();
    ctx.tupleFactory.registerClass<CUDAmetricsp>();
    ctx.tupleFactory.registerClass<CUDAallpairsshortestpathtuple>();
    ctx.tallyFactory.registerClass<CUDAncliquecounttally>();
    ctx.tupleFactory.registerClass<CUDAnwalksbetweentuple>();
    ctx.tupleFactory.registerClass<CUDAConnvtuple>();
    ctx.tallyFactory.registerClass<CUDAncliquecounttally>();
    ctx.setFactory.registerClass<CUDAConnset>();

}
