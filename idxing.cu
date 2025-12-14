#include <stdio.h>

__global__ void whoami(void){
    //blockIdx -> refers to block index in grid
    //threadIdx -> refers to thread index in block
    //blockDim -> dimensions of block
    //gridDim -> dimensions of grid
    int block_id = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.y * gridDim.y;

    int block_offset  = block_id * blockDim.x * blockDim.y * blockDim.z;

    int thread_offset = threadIdx.x + 
        threadIdx.y * blockDim.x +
        threadIdx.z * blockDim.x * blockDim.y;
    
    int id = block_offset + thread_offset;

    printf("%04d | Block(%d %d %d) = %3d | Thread(%d %d %d) = %3d\n",
        id,
        blockIdx.x, blockIdx.y, blockIdx.z, block_id,
        threadIdx.x, threadIdx.y, threadIdx.z, thread_offset
    );

}

// h_A -> Host variable A
// d_A -> device(GPU) variable A

//ptx -> parallel thread execution
//heirarchy grids -> blocks -> threads 
//each block has shared memory visible to threads in that block

//warp is hardware fixed number of threads that are managed together(32 for nvidia gpus)
//block is sliced into hardware warps

// __global__ runs on GPU, CPU can call this , to do fast operations on variables passed in
//__device__ Only GPU can call this

//cudaMalloc(address of a memory address, size)
//cudaMemcpy -> Copy from device to host, host to device, device to device

int main(int argc, char **argv){
    const int b_x = 2, b_y = 3, b_z = 4;
    const int t_x = 4, t_y = 4, t_z = 4;

    int blocks_per_grid = b_x * b_y * b_z;
    int threads_per_block = t_x * t_y * t_z;

    printf("%d blocks/grid\n", blocks_per_grid);
    printf("%d threads/block\n", threads_per_block);
    printf("%d total_threads\n", blocks_per_grid * threads_per_block);

    //dim3 -> 3D dimensions
    //we need to pass 3D dimensions to kernel launches as gpu runs on group of threads organized in 3D blocks and 3D grids
    //by default a group of 32 threads are executed together called warp
    //so both blocks and grids are better if in multiples of 32
    //else some threads will be idle in the last warp
    dim3 blocksPerGrid(b_x, b_y, b_z);
    dim3 threadsPerBlock(t_x, t_y, t_z);

    //this launches the kernel on GPU with given number of blocks per grid and threads per block
    whoami<<<blocksPerGrid, threadsPerBlock>>>();
    cudaDeviceSynchronize();
}