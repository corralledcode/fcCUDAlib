//
// Created by peter on 2026-12-17.
//

#ifndef FCCUDALIB_METRICS_CUH
#define FCCUDALIB_METRICS_CUH


#include <ameas.h>
#include "PluginAPI.h"


__global__ void bfs_eccentricity_kernel(
    int num_vertices,
    const int* __restrict__ row_offsets,
    const int* __restrict__ col_indices,
    int* __restrict__ eccentricities);

__global__ void circumference_dfs_kernel(
    int num_vertices,
    const uint64_t* __restrict__ adj_matrix,
    int* __restrict__ global_max_cycle);

struct Encoded_Edges
{
    std::vector<int> h_row_offsets;
    std::vector<int> h_col_indices;
    std::vector<uint64_t> h_adj_matrix;
};
struct Metrics
{
    int radius;
    int diameter;
    int circumference;
};


Encoded_Edges encoded_edges (graphtype* g);
Metrics ComputeMetrics( int N, Encoded_Edges edges );

class CUDAmetricsp : public set
{
public:
    setitr* takemeas(neighborstype* ns, const params& ps) override
    {
        auto E = encoded_edges(ns->g);
        auto metrics = ComputeMetrics( ns->g->dim, E );
        valms r, d, c;
        r.t = mtdiscrete;
        d.t = mtdiscrete;
        c.t = mtdiscrete;
        r.v.iv = metrics.radius;
        d.v.iv = metrics.diameter;
        c.v.iv = metrics.circumference;
        std::vector<valms> metricsvector {};
        metricsvector.push_back(r);
        metricsvector.push_back(d);
        metricsvector.push_back(c);
        auto m = new setitrmodeone(metricsvector);
        return m;
    }
    setitr* takemeas( const int idx, const params& ps )  override {
        return takemeas((*rec->nsptrs)[idx],ps);
    }
    CUDAmetricsp(mrecords* recin) : set(recin,"CUDAmetricsp","metrics <<radius, diameter, circumference>>") {}
};


#endif //FCCUDALIB_METRICS_CUH
