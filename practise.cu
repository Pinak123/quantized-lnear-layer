#include <cuda_runtime.h>
#include<stdio.h>
#define MAX_SIZE 1024
#define TILE_WIDTH 16
__global__ void add(int *A, int *B, int *C){
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < MAX_SIZE)
        C[idx] = A[idx] + B[idx];
}
__global__ void naiveGEMM (int *A, int *B, int *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        int sum = 0;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
__global__ void tiledGEMM( int *A , int *B , int *C , int N){
    __shared__ int tileA[16][16];
    __shared__ int tileB[16][16];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * blockDim.y + ty;
    int col = blockIdx.x * blockDim.x + tx;
    int sum = 0;
    for (int m = 0; m < (N + TILE_WIDTH - 1) / TILE_WIDTH; ++m) {
        if (row < N && m * TILE_WIDTH + tx < N) {
            tileA[ty][tx] = A[row * N + m * TILE_WIDTH + tx];
        } else {
            tileA[ty][tx] = 0;
        }
        if (col < N && m * TILE_WIDTH + ty < N) {
            tileB[ty][tx] = B[m * TILE_WIDTH + ty * N + col];
        } else {
            tileB[ty][tx] = 0;
        }
        __syncthreads();
        for (int k = 0; k < TILE_WIDTH; ++k) {
            sum += tileA[ty][k] * tileB[k][tx];
        }
        __syncthreads();
    }
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}


int main(){
    // make 2 matrics
    int *A = (int*)malloc(sizeof(int)* MAX_SIZE);
    int *B = (int*)malloc(sizeof(int)*MAX_SIZE);
    int *C = (int*)malloc(sizeof(int)*MAX_SIZE);
    // initialize the matrics
    for (int i = 0; i < MAX_SIZE; i++)
    {
        A[i] = i;
        B[i] = i;
    }
    // allocate device memory
    int *d_A, *d_B, *d_C;
    cudaMalloc((void**)&d_A, sizeof(int)*MAX_SIZE);
    cudaMalloc((void**)&d_B, sizeof(int)*MAX_SIZE);
    cudaMalloc((void**)&d_C, sizeof(int)*MAX_SIZE);
    // copy data from host to device
    cudaMemcpy(d_A, A, sizeof(int)*MAX_SIZE, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, sizeof(int)*MAX_SIZE, cudaMemcpyHostToDevice);

    // launch kernel
    int blockSize = 256;
    int numBlocks = (MAX_SIZE + blockSize - 1) / blockSize;
    add<<<numBlocks, blockSize>>>(d_A, d_B, d_C);

    // copy result from device to host
    cudaMemcpy(C, d_C, sizeof(int)*MAX_SIZE, cudaMemcpyDeviceToHost);


    // free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    // free host memory
    free(A);    
    free(B);
    free(C);
    return 0;
}