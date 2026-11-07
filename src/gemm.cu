#include<stdio.h>
#include<stdint.h>
#include<cuda_runtime.h>
#define TILE_SIZE 32
#include "../include/gemm.cuh"  

//Implementation of gpu facing function
void int8_gemm_cuda_device(
    const int8_t* d_A, const int8_t* d_B, int32_t* d_C,
    int M, int N, int K
)
{
    dim3 blockDim(16, 16);
    dim3 gridDim((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);

    int8_gemm<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
}


// Implementation of the cpu facing function
void int8_gemm_cuda(
    const int8_t* A, const int8_t* B, int32_t* C,
    int M, int N, int K
)
{
    // Implementation for CPU-facing function
    int8_t *d_A, *d_B;
    int32_t *d_C;
    cudaMalloc((void**)&d_A, M * K * sizeof(int8_t));
    cudaMalloc((void**)&d_B, K * N * sizeof(int8_t));
    cudaMalloc((void**)&d_C, M * N * sizeof(int32_t));

    cudaMemcpy(d_A, A, M * K * sizeof(int8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, K * N * sizeof(int8_t), cudaMemcpyHostToDevice); 


    int8_gemm_cuda_device(d_A, d_B, d_C, M, N, K);

    cudaError_t err = cudaGetLastError();

    if (err != cudaSuccess) {
        printf("Kernel launch error: %s\n",
            cudaGetErrorString(err));
    }

    err = cudaDeviceSynchronize();

    if (err != cudaSuccess) {
        printf("Kernel execution error: %s\n",
            cudaGetErrorString(err));
    }
    cudaMemcpy(C, d_C, M * N * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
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

        for (int i = 0; i < TILE_SIZE; ++i) {

            int a0 = As[threadIdx.y][i];
            int a1 = As[threadIdx.y + 16][i];

            int b0 = Bs[i][threadIdx.x];
            int b1 = Bs[i][threadIdx.x + 16];

            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum10 += a1 * b0;
            sum11 += a1 * b1;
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



