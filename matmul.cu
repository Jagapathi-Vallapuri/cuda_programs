#include<iostream>
#include<cuda_runtime.h>
#include<time.h>

//For matrix multiplication C = A * B

#define M 256
#define K 512
#define N 256
#define BLOCK_SIZE 32

void matmul_cpu(float *A, float *B, float *C, int m, int k, int n) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            C[i * n + j] = 0;
            for (int l = 0; l < k; l++) {
                C[i * n + j] += A[i * k + l] * B[l * n + j];
            }
        }
    }
}

// CUDA kernel for matrix multiplication
__global__ void matmul_gpu(float *A, float *B, float *C, int m, int k, int n){
    int r = blockIdx.y*blockDim.y + threadIdx.y;
    int c = blockIdx.x*blockDim.x + threadIdx.x;

    if(r < m && c < n){
        float sum = 0.0f;
        for(int l = 0; l < k; l++){
            sum += A[r*k + l] * B[l*n + c];
        }
        C[r*n + c] = sum;
    }
}


void init_matrix(float *mat, int r, int c){
    for(int i = 0; i < r*c; i++){
        mat[i] = static_cast <float> (rand()) / static_cast <float> (RAND_MAX);
    }
}

double get_time(){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(){

    float *h_A, *h_B, *h_C_cpu, *h_C_gpu;
    float *d_A, *d_B, *d_C;

    int size_A = M * K * sizeof(float);
    int size_B = K * N * sizeof(float);
    int size_C = M * N * sizeof(float);

    // Allocate host memory
    h_A = (float*)malloc(size_A);
    h_B = (float*)malloc(size_B);
    h_C_cpu = (float*)malloc(size_C);
    h_C_gpu = (float*)malloc(size_C);

    srand(time(NULL));
    init_matrix(h_A, M, K);
    init_matrix(h_B, K, N);

    // Allocate device memory
    cudaMalloc(&d_A, size_A);
    cudaMalloc(&d_B, size_B);
    cudaMalloc(&d_C, size_C);

    cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice);

    dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridDim((N + BLOCK_SIZE - 1) / BLOCK_SIZE, (M + BLOCK_SIZE - 1) / BLOCK_SIZE);

    printf("Warm-up runs...\n");
    for(int i = 0; i < 3; i++){
        matmul_cpu(h_A, h_B, h_C_cpu, M, K, N);
        matmul_gpu<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, K, N);
        cudaDeviceSynchronize();
    }


    printf("Benchmarking CPU...\n");
    double cpu_total_time = 0.0;
    for(int i = 0; i < 20; i++){
        double start_time = get_time();
        matmul_cpu(h_A, h_B, h_C_cpu, M, K, N);
        double end_time = get_time();
        cpu_total_time += end_time - start_time;
    }

    double cpu_avg_time = cpu_total_time / 20.0;

    printf("Benchmarking GPU...\n");
    double gpu_total_time = 0.0;
    for(int i = 0; i < 20; i++){
        double start_time = get_time();
        matmul_gpu<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, K, N);
        cudaDeviceSynchronize();
        double end_time = get_time();
        gpu_total_time += end_time - start_time;
    }

    double gpu_avg_time = gpu_total_time / 20.0;
    
    printf("Average CPU time: %f seconds\n", cpu_avg_time);
    printf("Average GPU time: %f seconds\n", gpu_avg_time);
    printf("Speedup: %fx\n", cpu_avg_time / gpu_avg_time);


    free(h_A);
    free(h_B);
    free(h_C_cpu);
    free(h_C_gpu);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}