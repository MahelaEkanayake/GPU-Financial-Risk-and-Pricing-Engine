#include <cuda_runtime.h>

#include <array>
#include <cstdlib>
#include <iostream>


constexpr int N = 8;


// CUDA error checking
bool checkCuda(cudaError_t error, const char* operation)
{
    if (error != cudaSuccess)
    {
        std::cerr << "CUDA Error during " << operation
                  << ": " << cudaGetErrorString(error)
                  << '\n';

        return false;
    }

    return true;
}


// GPU kernel
__global__ void multiplyByTwo(
    const float* input,
    float* output,
    int n)
{
    // Calculate global thread index
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    // Prevent out-of-bounds access
    if (index < n)
    {
        output[index] = input[index] * 2.0f;
    }
}


int main()
{
    // Host memory
    std::array<float, N> h_input{
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f
    };

    std::array<float, N> h_output{};


    // Device memory pointers
    float* d_input = nullptr;
    float* d_output = nullptr;


    // Memory configuration
    const std::size_t bytes = N * sizeof(float);

    constexpr int threadsPerBlock = 32;

    constexpr int blocks =
        (N + threadsPerBlock - 1) / threadsPerBlock;


    bool valid = true;
    int exitCode = EXIT_FAILURE;


    // STEP 1: Allocate GPU memory

    if (!checkCuda(
        cudaMalloc(
            reinterpret_cast<void**>(&d_input),
            bytes
        ),
        "Allocate input memory"))
    {
        goto cleanup;
    }


    if (!checkCuda(
        cudaMalloc(
            reinterpret_cast<void**>(&d_output),
            bytes
        ),
        "Allocate output memory"))
    {
        goto cleanup;
    }


    // STEP 2: Transfer input data from CPU to GPU

    if (!checkCuda(
        cudaMemcpy(
            d_input,
            h_input.data(),
            bytes,
            cudaMemcpyHostToDevice
        ),
        "Host to Device transfer"))
    {
        goto cleanup;
    }


    // STEP 3: Execute GPU kernel

    multiplyByTwo<<<blocks, threadsPerBlock>>>(
        d_input,
        d_output,
        N
    );


    if (!checkCuda(cudaGetLastError(), "Kernel launch"))
    {
        goto cleanup;
    }


    if (!checkCuda(
        cudaDeviceSynchronize(),
        "Kernel execution"))
    {
        goto cleanup;
    }


    // STEP 4: Transfer results from GPU to CPU

    if (!checkCuda(
        cudaMemcpy(
            h_output.data(),
            d_output,
            bytes,
            cudaMemcpyDeviceToHost
        ),
        "Device to Host transfer"))
    {
        goto cleanup;
    }


    // STEP 5: Validate results

    for (int i = 0; i < N; ++i)
    {
        if (h_output[i] != h_input[i] * 2.0f)
        {
            valid = false;
            break;
        }
    }


    // Display results

    std::cout << "CUDA Memory Allocation Experiment\n\n";

    std::cout << "Input elements: " << N << '\n';
    std::cout << "Memory allocated per array: "
              << bytes << " bytes\n";

    std::cout << "Threads per block: "
              << threadsPerBlock << '\n';

    std::cout << "Number of blocks: "
              << blocks << "\n\n";


    std::cout << "Input -> Output\n";

    for (int i = 0; i < N; ++i)
    {
        std::cout << h_input[i] << " -> "
                  << h_output[i] << '\n';
    }


    std::cout << "\nValidation: "
              << (valid ? "PASS" : "FAIL")
              << '\n';

    exitCode = valid ? EXIT_SUCCESS : EXIT_FAILURE;


cleanup:

    // STEP 6: Release GPU memory

    if (d_input)
    {
        cudaFree(d_input);
    }

    if (d_output)
    {
        cudaFree(d_output);
    }

    return exitCode;
}