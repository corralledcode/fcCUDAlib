//
// Created by peter on 2026-12-17.
//

#include "metrics.cuh"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <ameas.h>
#include <cstdint>
#include <climits>
#include "PluginAPI.h"
#include "graphs.h"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// ============================================================================
// 1. BIT-PARALLEL BFS KERNEL FOR RADIUS & DIAMETER
// Processes 64 source vertices simultaneously per block using uint64_t bitsets.
// ============================================================================
__global__ void bfs_eccentricity_kernel(
    int num_vertices,
    const int* __restrict__ row_offsets,
    const int* __restrict__ col_indices,
    int* __restrict__ eccentricities)
{
    int batch_idx = blockIdx.x;
    int start_v = batch_idx * 64;
    if (start_v >= num_vertices) return;

    int batch_size = min(64, num_vertices - start_v);

    // Shared memory arrays for frontier, next_frontier, and visited bitmasks
    extern __shared__ uint64_t shared_mem[];
    uint64_t* visited       = shared_mem;
    uint64_t* frontier      = shared_mem + num_vertices;
    uint64_t* next_frontier = shared_mem + 2 * num_vertices;

    // Initialize bitmasks
    for (int v = threadIdx.x; v < num_vertices; v += blockDim.x) {
        visited[v] = 0ULL;
        frontier[v] = 0ULL;
        next_frontier[v] = 0ULL;
    }
    __syncthreads();

    // Set initial sources (vertex start_v + i gets bit i)
    if (threadIdx.x < batch_size) {
        int v = start_v + threadIdx.x;
        uint64_t bit = (1ULL << threadIdx.x);
        visited[v] = bit;
        frontier[v] = bit;
    }
    __syncthreads();

    int level = 0;
    int max_dist[64];
    for (int i = threadIdx.x; i < 64; i += blockDim.x) {
        max_dist[i] = 0;
    }

    __shared__ int active_flag;

    while (true) {
        if (threadIdx.x == 0) active_flag = 0;
        __syncthreads();

        // Expand frontier
        for (int u = threadIdx.x; u < num_vertices; u += blockDim.x) {
            uint64_t f_u = frontier[u];
            if (f_u != 0ULL) {
                int start_edge = row_offsets[u];
                int end_edge = row_offsets[u + 1];
                for (int e = start_edge; e < end_edge; ++e) {
                    int v = col_indices[e];
                    // Atomically OR the 64-bit frontier into neighbor v
                    atomicOr((unsigned long long*)&next_frontier[v], (unsigned long long)f_u);
                }
            }
        }
        __syncthreads();

        // Filter out already visited vertices and update state
        int local_active = 0;
        for (int v = threadIdx.x; v < num_vertices; v += blockDim.x) {
            uint64_t new_visits = next_frontier[v] & (~visited[v]);
            frontier[v] = new_visits;
            next_frontier[v] = 0ULL;
            if (new_visits != 0ULL) {
                visited[v] |= new_visits;
                local_active = 1;
            }
        }

        if (local_active) {
            atomicOr(&active_flag, 1);
        }
        __syncthreads();

        if (active_flag == 0) break;

        level++;
        // Record distance for any source tree that discovered new nodes at this level
        for (int v = threadIdx.x; v < num_vertices; v += blockDim.x) {
            uint64_t f_v = frontier[v];
            while (f_v != 0ULL) {
                int bit_pos = __ffsll(f_v) - 1;
                atomicMax(&eccentricities[start_v + bit_pos], level);
                f_v &= (f_v - 1); // Clear lowest set bit
            }
        }
        __syncthreads();
    }

    // Check for disconnected components (if visited count < num_vertices, eccentricity = INF)
    if (threadIdx.x < batch_size) {
        int src_bit = threadIdx.x;
        uint64_t mask = (1ULL << src_bit);
        int reached = 0;
        for (int v = 0; v < num_vertices; ++v) {
            if (visited[v] & mask) reached++;
        }
        if (reached < num_vertices) {
            eccentricities[start_v + src_bit] = INT_MAX;
        }
    }
}

// ============================================================================
// 2. PARALLEL DFS KERNEL FOR CIRCUMFERENCE (LONGEST SIMPLE CYCLE)
// Note: Uses 64-bit bitmask for visited vertices (supports N <= 64 directly;
// extend to uint64_t visited[4] for up to 256 vertices).
// ============================================================================
__global__ void circumference_dfs_kernel(
    int num_vertices,
    const uint64_t* __restrict__ adj_matrix,
    int* __restrict__ global_max_cycle)
{
    int start_node = blockIdx.x * blockDim.x + threadIdx.x;
    if (start_node >= num_vertices) return;

    // Explicit stack for iterative DFS to avoid GPU call-stack overflow
    int stack_node[64];
    uint64_t stack_neighbors[64];
    uint64_t visited = (1ULL << start_node);

    int depth = 0;
    stack_node[0] = start_node;
    // Symmetry breaking: only visit neighbors > start_node to avoid duplicate cycles
    uint64_t valid_mask = ~((1ULL << (start_node + 1)) - 1);
    stack_neighbors[0] = adj_matrix[start_node] & valid_mask;

    int local_best = 0;

    while (depth >= 0) {
        uint64_t avail = stack_neighbors[depth];
        if (avail == 0ULL) {
            // Backtrack
            visited &= ~(1ULL << stack_node[depth]);
            depth--;
            continue;
        }

        // Pop next neighbor
        int next_v = __ffsll(avail) - 1;
        stack_neighbors[depth] &= ~(1ULL << next_v);

        int current_len = depth + 1;

        // Check if next_v connects back to start_node (forming a cycle of length current_len + 1)
        if (current_len >= 2 && (adj_matrix[next_v] & (1ULL << start_node))) {
            int cycle_len = current_len + 1;
            if (cycle_len > local_best) {
                local_best = cycle_len;
            }
        }

        // Prune: if remaining unvisited nodes + current_len + 1 <= local_best, stop this branch
        int remaining = __popcll((~visited) & valid_mask);
        if (current_len + remaining > local_best) {
            visited |= (1ULL << next_v);
            depth++;
            stack_node[depth] = next_v;
            stack_neighbors[depth] = adj_matrix[next_v] & (~visited) & valid_mask;
        }
    }

    if (local_best > 0) {
        atomicMax(global_max_cycle, local_best);
    }
}





// ============================================================================
// HOST DRIVER CODE
// ============================================================================

Encoded_Edges encoded_edges (graphtype* g)
{
    int N = g->dim;
    std::vector<std::pair<int, int>> edges;
    for (int i = 0; i < N; ++i)
    {
        for (int j = i+1; j < N; ++j)
            if (g->adjacencymatrix[i*N + j])
                edges.push_back(std::make_pair(i, j));
    }

    // Build CSR (for BFS) and Bitset Adjacency Matrix (for Circumference)
    std::vector<std::vector<int>> adj(N);
    std::vector<uint64_t> h_adj_matrix(N, 0ULL);


    for (auto& e : edges) {
        adj[e.first].push_back(e.second);
        adj[e.second].push_back(e.first);
        h_adj_matrix[e.first] |= (1ULL << e.second);
        h_adj_matrix[e.second] |= (1ULL << e.first);
    }

    std::vector<int> h_row_offsets(N + 1, 0);
    std::vector<int> h_col_indices;
    for (int i = 0; i < N; ++i) {
        h_row_offsets[i + 1] = h_row_offsets[i] + adj[i].size();
        for (int neighbor : adj[i]) {
            h_col_indices.push_back(neighbor);
        }
    }
    Encoded_Edges res;
    res.h_row_offsets = h_row_offsets;
    res.h_col_indices = h_col_indices;
    res.h_adj_matrix = h_adj_matrix;
    return res;
}


Metrics ComputeMetrics( int N, Encoded_Edges edges )
{
    // Allocate Device Memory
    int *d_row_offsets, *d_col_indices, *d_eccentricities, *d_max_cycle;
    uint64_t* d_adj_matrix;

    auto h_col_indices = edges.h_col_indices;
    auto h_row_offsets = edges.h_row_offsets;
    auto h_adj_matrix = edges.h_adj_matrix;

    CUDA_CHECK(cudaMalloc(&d_row_offsets, (N + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_indices, h_col_indices.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_eccentricities, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_adj_matrix, N * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_max_cycle, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_row_offsets, h_row_offsets.data(), (N + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col_indices, h_col_indices.data(), h_col_indices.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_adj_matrix, h_adj_matrix.data(), N * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_eccentricities, 0, N * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_max_cycle, 0, sizeof(int)));

    // 1. Launch BFS Kernel for Radius & Diameter
    int num_batches = (N + 63) / 64;
    int threads_per_block = 256;
    size_t shared_mem_bytes = 3 * N * sizeof(uint64_t);

    bfs_eccentricity_kernel<<<num_batches, threads_per_block, shared_mem_bytes>>>(
        N, d_row_offsets, d_col_indices, d_eccentricities
    );
    CUDA_CHECK(cudaDeviceSynchronize());

    // 2. Launch DFS Kernel for Circumference
    int dfs_blocks = (N + 63) / 64;
    circumference_dfs_kernel<<<dfs_blocks, 64>>>(N, d_adj_matrix, d_max_cycle);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Retrieve Results
    std::vector<int> h_ecc(N);
    int h_circumference = 0;
    CUDA_CHECK(cudaMemcpy(h_ecc.data(), d_eccentricities, N * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_circumference, d_max_cycle, sizeof(int), cudaMemcpyDeviceToHost));

    int radius = INT_MAX;
    int diameter = 0;
    for (int i = 0; i < N; ++i) {
        radius = std::min(radius, h_ecc[i]);
        diameter = std::max(diameter, h_ecc[i]);
    }
    Metrics res {};
    res.radius = radius == INT_MAX ? -1 : radius;
    res.diameter = radius == INT_MAX ? -1 : diameter;
    res.circumference = h_circumference;

    // Cleanup
    cudaFree(d_row_offsets);
    cudaFree(d_col_indices);
    cudaFree(d_eccentricities);
    cudaFree(d_adj_matrix);
    cudaFree(d_max_cycle);

    return res;
}

/*
### Key Implementation Details & Scaling Notes

1. **Shared Memory Limits (`bfs_eccentricity_kernel`):**
   * The BFS kernel uses `3 * N * 8` bytes of shared memory per block. On modern GPUs with 48 KB–100 KB of shared memory per SM, this supports graphs up to **\(N \approx 2,000\text{--}4,000\) vertices** directly in shared memory.
   * For larger graphs (\(N > 4,000\)), move `visited`, `frontier`, and `next_frontier` into global memory (`cudaMalloc`) and index them by `[batch_idx * N + v]`.

2. **Vertex Count Limits (`circumference_dfs_kernel`):**
   * The DFS kernel packs the graph adjacency matrix and visited sets into `uint64_t` bitmasks, which works out of the box for **\(N \le 64\)**.
   * To scale circumference up to **\(N \le 256\)** (or \(512\)), replace `uint64_t` with a small struct `struct Bitset256 { uint64_t w[4]; };` and apply bitwise operations across the 4 words, keeping the stack in registers/local memory.
   * Because circumference is NP-hard, graphs with high edge density and \(N > 50\) will experience exponential branching; **biconnected component decomposition** (articulation point pruning) on the host before launching the GPU kernel dramatically reduces search space, as any simple cycle must lie entirely within a single biconnected component.

3. **Compilation:**
   ```bash
   nvcc -O3 -arch=native graph_metrics.cu -o graph_metrics

   */