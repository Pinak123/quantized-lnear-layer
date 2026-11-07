#include<stdio.h>
#include<stdint.h>
#include<cuda_runtime.h>
#define TILE_SIZE 32


__global__ void int8_gemm(
    const int8_t* A, const int8_t* B, int32_t* C,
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
                    As[s_row][s_col] = A[global_row_A * K + global_col_A];
                } else {
                    As[s_row][s_col] = 0.0f; // Now correctly zero-pads all out-of-bounds elements
                }
                
                // Calculate the global coordinates for Matrix B
                int global_row_B = (t * TILE_SIZE) + s_row;
                int global_col_B = (blockIdx.x * TILE_SIZE) + s_col;
                
                // Load Matrix B Tile
                if (global_row_B < K && global_col_B < N) {
                    Bs[s_row][s_col] = B[global_row_B * N + global_col_B];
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
        C[row * N + col] = sum00;

    if (row < M && col + 16 < N)
        C[row * N + col + 16] = sum01;

    if (row + 16 < M && col < N)
        C[(row + 16) * N + col] = sum10;

    if (row + 16 < M && col + 16 < N)
        C[(row + 16) * N + col + 16] = sum11;
}









int main(){
    int M = 1024;
    int K = 1024;
    int N = 1024;

    int8_t *h_A = (int8_t*)malloc(M * K * sizeof(int8_t));
    int8_t *h_B = (int8_t*)malloc(K * N * sizeof(int8_t));
    int32_t *h_C = (int32_t*)malloc(M * N * sizeof(int32_t));
    for (int i = 0; i < M * K; i++)
    {
        h_A[i] = (int8_t)((i % 10) - 5);
    }

    for (int i = 0; i < K * N; i++)
    {
        h_B[i] = (int8_t)((i % 10) - 5);
    }
    int8_t *d_A, *d_B;
    int32_t *d_C;
    cudaMalloc(&d_A, M*K*sizeof(int8_t));
    cudaMalloc(&d_B, K*N*sizeof(int8_t));
    cudaMalloc(&d_C, M*N*sizeof(int32_t));

    cudaMemcpy(d_A, h_A, M*K*sizeof(int8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, K*N*sizeof(int8_t), cudaMemcpyHostToDevice);

    dim3 blockSize(16, 16);
    dim3 gridSize((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);


    // Warm-up kernel launch    
    int8_gemm<<<gridSize, blockSize>>>(d_A, d_B, d_C, M, N, K);
    cudaError_t err = cudaGetLastError();

    if (err != cudaSuccess)
    {
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));
    } ;  
    cudaDeviceSynchronize();


    // Benchmarking the kernel execution time
    float milliseconds = 0;
    for (int i = 0; i < 10; i++)
    {
        int8_gemm<<<gridSize, blockSize>>>(
            d_A,
            d_B,
            d_C,
            M,
            N,
            K
        );
    }

    cudaDeviceSynchronize();

    cudaEventRecord(start);

    for (int i = 0; i < 100; i++)
    {
        int8_gemm<<<gridSize, blockSize>>>(
            d_A,
            d_B,
            d_C,
            M,
            N,
            K
        );
    }

    cudaEventRecord(stop);

    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&milliseconds, start, stop);
    cudaMemcpy(h_C, d_C, M*N*sizeof(int32_t), cudaMemcpyDeviceToHost);

    for (int row = 0; row < M; row++) {
        for (int col = 0; col < N; col++) {

            int32_t expected = 0;

            for (int k = 0; k < K; k++) {
                expected +=
                    (int32_t)h_A[row * K + k] *
                    (int32_t)h_B[k * N + col];
            }

            if (h_C[row * N + col] != expected) {
                printf("Mismatch at [%d][%d]: GPU=%d CPU=%d\n",
                    row, col,
                    h_C[row * N + col],
                    expected);
                return 1;
            }
        }
    }

printf("Result is correct!\n");

    
    printf(
        "Average kernel time: %.3f ms\n",
        milliseconds / 100.0f
    );
    if (err != cudaSuccess)
    {
        printf("Kernel execution error: %s\n", cudaGetErrorString(err));
    };


    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

}