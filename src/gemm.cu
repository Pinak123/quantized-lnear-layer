#include<stdio.h>
#include<stdint.h>
#include<cuda_runtime.h>
#define TILE_SIZE 32
#include "../include/gemm.cuh"  


__device__ __forceinline__
int32_t pack_int8x4(
    int8_t x0,
    int8_t x1,
    int8_t x2,
    int8_t x3
) {
    uint32_t packed = 0;

    packed |= (uint32_t)(uint8_t)x0;
    packed |= (uint32_t)(uint8_t)x1 << 8;
    packed |= (uint32_t)(uint8_t)x2 << 16;
    packed |= (uint32_t)(uint8_t)x3 << 24;

    return (int32_t)packed;
}

__device__ __forceinline__
int32_t load_int8x4(const int8_t* ptr) {
    return *reinterpret_cast<const int32_t*>(ptr);
}

//Implementation of gpu facing function
cudaError_t int8_gemm_cuda_device(
    const int8_t* d_A,
    const int8_t* d_B,
    int32_t* d_C,
    int M, int N, int K
)
{
    if (!d_A || !d_B || !d_C || M <= 0 || N <= 0 || K <= 0) {
        return cudaErrorInvalidValue;
    }

    dim3 blockDim(16, 16);

    dim3 gridDim(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (M + TILE_SIZE - 1) / TILE_SIZE
    );

    int8_gemm<<<gridDim, blockDim>>>(
        d_A, d_B, d_C, M, N, K
    );

    return cudaGetLastError();
}

// Implementation of the cpu facing function
cudaError_t int8_gemm_cuda(
    const int8_t* A,
    const int8_t* B,
    int32_t* C,
    int M, int N, int K
)
{
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        return cudaErrorInvalidValue;
    }

    int8_t* d_A = nullptr;
    int8_t* d_B = nullptr;
    int32_t* d_C = nullptr;

    cudaError_t err = cudaMalloc(
        (void**)&d_A, (size_t)M * K * sizeof(int8_t)
    );

    if (err != cudaSuccess) goto cleanup;

    err = cudaMalloc(
        (void**)&d_B, (size_t)K * N * sizeof(int8_t)
    );

    if (err != cudaSuccess) goto cleanup;

    err = cudaMalloc(
        (void**)&d_C, (size_t)M * N * sizeof(int32_t)
    );

    if (err != cudaSuccess) goto cleanup;

    err = cudaMemcpy(
        d_A, A, (size_t)M * K * sizeof(int8_t),
        cudaMemcpyHostToDevice
    );

    if (err != cudaSuccess) goto cleanup;

    err = cudaMemcpy(
        d_B, B, (size_t)K * N * sizeof(int8_t),
        cudaMemcpyHostToDevice
    );

    if (err != cudaSuccess) goto cleanup;

    err = int8_gemm_cuda_device(d_A, d_B, d_C, M, N, K);

    if (err != cudaSuccess) goto cleanup;

    // Wait for the GPU to finish and detect execution errors.
    err = cudaDeviceSynchronize();

    if (err != cudaSuccess) goto cleanup;

    err = cudaMemcpy(
        C, d_C, (size_t)M * N * sizeof(int32_t),
        cudaMemcpyDeviceToHost
    );

cleanup:

    if (d_A) cudaFree(d_A);
    if (d_B) cudaFree(d_B);
    if (d_C) cudaFree(d_C);

    return err;
}

__global__ void int8_gemm(
    const int8_t* d_A, const int8_t* d_B, int32_t* d_C,
    int M, int N, int K
)
{
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    __shared__ int8_t As[TILE_SIZE][TILE_SIZE];
    __shared__ int8_t Bs[TILE_SIZE][TILE_SIZE];
    __shared__ int32_t B_packed[TILE_SIZE][TILE_SIZE / 4];

    int32_t sum00 = 0;
    int32_t sum01 = 0;
    int32_t sum10 = 0;
    int32_t sum11 = 0;

    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; ++t) {

        // Load A and B
        int tx  = threadIdx.x;
        int ty = threadIdx.y;
        //loop over 4 quadrants 
        for (int i=0 ; i<2 ; i++){
            for (int j=0 ; j<2 ; j++){
                int s_row = ty + (i*16);
                int s_col = tx + (j*16);
                // Calculate the global coordinates of the Matrix A 
                int global_row_A = (blockIdx.y * TILE_SIZE) + s_row; 
                int global_col_A = (t * TILE_SIZE) + s_col;
                
                // Load Matrix A Tile with proper boundary checks for EVERY quadrant
                if (global_row_A < M && global_col_A < K) {
                    As[s_row][s_col] = d_A[global_row_A * K + global_col_A];
                } else {
                    As[s_row][s_col] = 0.0f; // Now correctly zero-pads all out-of-bounds elements
                }
                
                // Calculate the global coordinates for Matrix B
                int global_row_B = (t * TILE_SIZE) + s_row;
                int global_col_B = (blockIdx.x * TILE_SIZE) + s_col;
                
                // Load Matrix B Tile
                if (global_row_B < K && global_col_B < N) {
                    Bs[s_row][s_col] = d_B[global_row_B * N + global_col_B];
                } else {
                    Bs[s_row][s_col] = 0.0f;
                }
            }
        }

            __syncthreads();
            int tid = threadIdx.y * blockDim.x + threadIdx.x;

            int n = tid / (TILE_SIZE / 4);
            int g = tid % (TILE_SIZE / 4);

            B_packed[n][g] = pack_int8x4(
                Bs[4 * g][n],
                Bs[4 * g + 1][n],
                Bs[4 * g + 2][n],
                Bs[4 * g + 3][n]
            );
            __syncthreads();

            for (int i = 0; i < TILE_SIZE; i += 4) {

            // A row 0: four consecutive K values
            int32_t a0 = load_int8x4(&As[threadIdx.y][i]);
            // A row 1: four consecutive K values
            int32_t a1 = load_int8x4(&As[threadIdx.y+16][i]);

            int g = i / 4;

            int32_t b0 = B_packed[threadIdx.x][g];
            int32_t b1 = B_packed[threadIdx.x + 16][g];

            sum00 = __dp4a(a0, b0, sum00);
            sum01 = __dp4a(a0, b1, sum01);
            sum10 = __dp4a(a1, b0, sum10);
            sum11 = __dp4a(a1, b1, sum11);
        }
        __syncthreads();
    }

    if (row < M && col < N)
        d_C[row * N + col] = sum00;

    if (row < M && col + 16 < N)
        d_C[row * N + col + 16] = sum01;

    if (row + 16 < M && col < N)
        d_C[(row + 16) * N + col] = sum10;

    if (row + 16 < M && col + 16 < N)
        d_C[(row + 16) * N + col + 16] = sum11;
}



