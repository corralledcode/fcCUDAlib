//
// Created by peter on 2026-12-20.
//

#ifndef FCCUDALIB_CUDAGRAPH_CUH
#define FCCUDALIB_CUDAGRAPH_CUH

#pragma once

#include "cuda.cuh"
using CUDAvertextype = int;




__device__  void CUDAcomputeneighborslistsingle(const CUDAgraph* g, CUDAneighbors* ns, const int index);

__global__ inline void CUDAcomputeneighborslist( const CUDAgraph* g, CUDAneighbors* ns);

__device__ inline CUDAneighbors* newCUDAneighbors(CUDAgraph& g);
inline void hostnewCUDAneighbors(CUDAgraph* d_g, CUDAneighbors* d_ns, int dim );
inline void hostdeleteCUDAneighbors(CUDAneighbors* ns);
__device__ inline void deleteCUDAneighbors(CUDAneighbors& ns);
__device__ inline void CUDAcopygraph( const CUDAgraph* g1, CUDAgraph* g2 );
__global__ inline void CUDAneighborcount( int* out, bool* adjmatrix, int dim );

__global__ inline void CUDAsquarematrixmultiply( int* out, int* in1, int* in2, const int dim );


__device__ int CUDApathsbetweenmin( const CUDAgraph* g, const CUDAneighbors* ns, CUDAvertextype v1, CUDAvertextype v2, int min );

__device__ int CUDApathsbetweencount( const CUDAgraph* g, const CUDAneighbors* ns, const CUDAvertextype v1, const CUDAvertextype v2 );

__global__ void CUDAverticesconnectedmatrix( bool* out, bool* adj, const int dim);

__global__ void cc_hook(const int* src, const int* dst, int* parent, int num_edges, bool* d_changed);

// Step 2: Pointer Jumping - Shortens the paths to the root component representative (this is the Shiloach-Vishkin algorithm)
__global__ void cc_pointer_jump(int* parent, int num_vertices);

// Host Driver Function (this is the Shiloach-Vishkin algorithm)
void find_connected_components(const std::vector<int>& h_src, const std::vector<int>& h_dst, int num_vertices,
    std::vector<int>& h_parent);

__global__ inline void CUDAneighborcount( int* out, bool* adjmatrix, int dim );
__global__ inline void CUDAsquarematrixmultiply( int* out, int* in1, int* in2, const int dim );
__global__ inline void CUDAverticesconnectedmatrix( bool* out, bool* adj, const int dim);


#endif //FCCUDALIB_CUDAGRAPH_CUH