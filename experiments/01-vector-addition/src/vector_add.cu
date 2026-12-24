#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>
#include <vector>

// CUDA error checking
void checkCuda(cudaError_t error, const char* operation)
{
    if (error != cudaSuccess)
    {
        std::cerr << "CUDA error during " << operation
                  << ": " << cudaGetErrorString(error)
                  << '\n';

        std::exit(EXIT_FAILURE);
    }
}


// GPU kernel
__global__ void vectorAdd(
    const float* A,
    const float* B,
    float* C,
    int N)
{
    // Calculate global thread index
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    // Prevent out-of-bounds access
    if (index < N)
    {
        C[index] = A[index] + B[index];
    }
}


int main()
{
    // Number of elements
    constexpr int N = 1 << 20;

    // GPU execution configuration
    constexpr int threadsPerBlock = 256;

    const int blocks =
        (N + threadsPerBlock - 1) / threadsPerBlock;

    const std::size_t bytes = N * sizeof(float);


    // Host memory (CPU)
    std::vector<float> h_A(N);
    std::vector<float> h_B(N);
    std::vector<float> h_C(N);


    // Initialize input vectors
    for (int i = 0; i < N; ++i)
    {
        h_A[i] = static_cast<float>(i);
        h_B[i] = static_cast<float>(i * 10);
    }


    // Device memory (GPU)
    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;


    // Allocate GPU memory
    checkCuda(
        cudaMalloc(reinterpret_cast<void**>(&d_A), bytes),
        "cudaMalloc A"
    );

    checkCuda(
        cudaMalloc(reinterpret_cast<void**>(&d_B), bytes),
        "cudaMalloc B"
    );

    checkCuda(
        cudaMalloc(reinterpret_cast<void**>(&d_C), bytes),
        "cudaMalloc C"
    );


    // Transfer input vectors: CPU -> GPU
    checkCuda(
        cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice),
        "Copy A to GPU"
    );

    checkCuda(
        cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice),
        "Copy B to GPU"
    );


    // Launch CUDA kernel
    vectorAdd<<<blocks, threadsPerBlock>>>(
        d_A, d_B, d_C, N
    );


    // Check kernel launch errors
    checkCuda(cudaGetLastError(), "Kernel launch");

    // Wait for GPU execution
    checkCuda(cudaDeviceSynchronize(), "Kernel execution");


    // Transfer results: GPU -> CPU
    checkCuda(
        cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost),
        "Copy results to CPU"
    );


    // Validate results
    int errors = 0;

    for (int i = 0; i < N; ++i)
    {
        if (h_C[i] != h_A[i] + h_B[i])
        {
            ++errors;
        }
    }


    // Display results
    std::cout << "Vector Addition - CUDA\n\n";

    std::cout << "Elements: " << N << '\n';
    std::cout << "Threads per block: " << threadsPerBlock << '\n';
    std::cout << "Number of blocks: " << blocks << '\n';

    std::cout << "Validation errors: " << errors << '\n';

    std::cout << "Validation: "
              << (errors == 0 ? "PASS" : "FAIL")
              << '\n';

    std::cout << "\nFirst five results:\n";

    for (int i = 0; i < 5; ++i)
    {
        std::cout << h_A[i] << " + "
                  << h_B[i] << " = "
                  << h_C[i] << '\n';
    }


    // Release GPU memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);


    return errors == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
