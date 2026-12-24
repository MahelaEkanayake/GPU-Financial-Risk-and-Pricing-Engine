#include <cuda_runtime.h>

#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>


constexpr int THREADS_PER_BLOCK = 256;
constexpr int ITERATIONS = 30;


// CUDA error checking
void checkCuda(cudaError_t error, const char* operation)
{
    if (error != cudaSuccess)
    {
        std::cerr << "CUDA Error during " << operation
                  << ": " << cudaGetErrorString(error)
                  << '\n';

        std::exit(EXIT_FAILURE);
    }
}


// GPU computation
__global__ void scaleKernel(
    const float* input,
    float* output,
    std::size_t n)
{
    std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (index < n)
    {
        output[index] = input[index] * 2.0f;
    }
}


// Measure average GPU execution time
template <typename Operation>
float benchmarkOperation(
    cudaEvent_t start,
    cudaEvent_t stop,
    cudaStream_t stream,
    Operation operation)
{
    float totalMilliseconds = 0.0f;

    for (int i = 0; i < ITERATIONS; ++i)
    {
        checkCuda(
            cudaEventRecord(start, stream),
            "Record start event"
        );

        operation();

        checkCuda(
            cudaEventRecord(stop, stream),
            "Record stop event"
        );

        checkCuda(
            cudaEventSynchronize(stop),
            "Synchronize stop event"
        );

        float elapsedMilliseconds = 0.0f;

        checkCuda(
            cudaEventElapsedTime(
                &elapsedMilliseconds,
                start,
                stop
            ),
            "Calculate elapsed time"
        );

        totalMilliseconds += elapsedMilliseconds;
    }

    return totalMilliseconds / ITERATIONS;
}


// Run benchmark for one input size
void runBenchmark(std::size_t N,
                  cudaStream_t stream,
                  cudaEvent_t start,
                  cudaEvent_t stop,
                  std::ofstream& csv)
{
    const std::size_t bytes = N * sizeof(float);

    const int blocks =
        static_cast<int>(
            (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK
        );

    // Pinned host memory
    float* h_input = nullptr;
    float* h_output = nullptr;

    // GPU device memory
    float* d_input = nullptr;
    float* d_output = nullptr;


    // Allocate pinned host memory
    checkCuda(
        cudaMallocHost(
            reinterpret_cast<void**>(&h_input),
            bytes
        ),
        "Allocate pinned input memory"
    );

    checkCuda(
        cudaMallocHost(
            reinterpret_cast<void**>(&h_output),
            bytes
        ),
        "Allocate pinned output memory"
    );


    // Allocate GPU memory
    checkCuda(
        cudaMalloc(
            reinterpret_cast<void**>(&d_input),
            bytes
        ),
        "Allocate device input memory"
    );

    checkCuda(
        cudaMalloc(
            reinterpret_cast<void**>(&d_output),
            bytes
        ),
        "Allocate device output memory"
    );


    // Initialize input data
    for (std::size_t i = 0; i < N; ++i)
    {
        h_input[i] =
            static_cast<float>(i % 1000) * 0.25f;
    }


    // Warm-up
    for (int i = 0; i < 5; ++i)
    {
        checkCuda(
            cudaMemcpyAsync(
                d_input,
                h_input,
                bytes,
                cudaMemcpyHostToDevice,
                stream
            ),
            "Warm-up H2D"
        );

        scaleKernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(
            d_input,
            d_output,
            N
        );

        checkCuda(
            cudaGetLastError(),
            "Warm-up kernel launch"
        );

        checkCuda(
            cudaMemcpyAsync(
                h_output,
                d_output,
                bytes,
                cudaMemcpyDeviceToHost,
                stream
            ),
            "Warm-up D2H"
        );
    }

    checkCuda(
        cudaStreamSynchronize(stream),
        "Warm-up synchronization"
    );


    // H2D benchmark
    float h2dTime = benchmarkOperation(
        start,
        stop,
        stream,
        [&]()
        {
            checkCuda(
                cudaMemcpyAsync(
                    d_input,
                    h_input,
                    bytes,
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "H2D transfer"
            );
        }
    );


    // Kernel benchmark
    float kernelTime = benchmarkOperation(
        start,
        stop,
        stream,
        [&]()
        {
            scaleKernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(
                d_input,
                d_output,
                N
            );

            checkCuda(
                cudaGetLastError(),
                "Kernel launch"
            );
        }
    );


    // D2H benchmark
    float d2hTime = benchmarkOperation(
        start,
        stop,
        stream,
        [&]()
        {
            checkCuda(
                cudaMemcpyAsync(
                    h_output,
                    d_output,
                    bytes,
                    cudaMemcpyDeviceToHost,
                    stream
                ),
                "D2H transfer"
            );
        }
    );


    // End-to-end benchmark
    float totalTime = benchmarkOperation(
        start,
        stop,
        stream,
        [&]()
        {
            checkCuda(
                cudaMemcpyAsync(
                    d_input,
                    h_input,
                    bytes,
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "Pipeline H2D"
            );

            scaleKernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(
                d_input,
                d_output,
                N
            );

            checkCuda(
                cudaGetLastError(),
                "Pipeline kernel"
            );

            checkCuda(
                cudaMemcpyAsync(
                    h_output,
                    d_output,
                    bytes,
                    cudaMemcpyDeviceToHost,
                    stream
                ),
                "Pipeline D2H"
            );
        }
    );


    // Validate results
    int errors = 0;

    for (std::size_t i = 0; i < N; ++i)
    {
        if (h_output[i] != h_input[i] * 2.0f)
        {
            ++errors;
        }
    }


    // Display results
    std::cout << "\n====================================\n";

    std::cout << "Elements: " << N << '\n';
    std::cout << "Data size: "
              << bytes / (1024.0 * 1024.0)
              << " MiB\n";

    std::cout << "Blocks: " << blocks << '\n';
    std::cout << "Threads per block: "
              << THREADS_PER_BLOCK << '\n';

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "\nH2D transfer: "
              << h2dTime << " ms\n";

    std::cout << "Kernel execution: "
              << kernelTime << " ms\n";

    std::cout << "D2H transfer: "
              << d2hTime << " ms\n";

    std::cout << "End-to-end execution: "
              << totalTime << " ms\n";

    std::cout << "Validation errors: "
              << errors << '\n';

    std::cout << "Validation: "
              << (errors == 0 ? "PASS" : "FAIL")
              << '\n';


    // Save CSV results
    csv << N << ','
        << bytes << ','
        << h2dTime << ','
        << kernelTime << ','
        << d2hTime << ','
        << totalTime << ','
        << errors << '\n';


    // Release GPU memory
    checkCuda(cudaFree(d_input), "Free device input");
    checkCuda(cudaFree(d_output), "Free device output");

    // Release pinned host memory
    checkCuda(cudaFreeHost(h_input), "Free host input");
    checkCuda(cudaFreeHost(h_output), "Free host output");
}


int main()
{
    // Identify GPU
    cudaDeviceProp device{};

    checkCuda(
        cudaGetDeviceProperties(&device, 0),
        "Get GPU properties"
    );

    std::cout << "GPU: " << device.name << '\n';

    std::cout << "CUDA Memory Transfer Benchmark\n";

    std::cout << "Iterations per measurement: "
              << ITERATIONS << '\n';


    // Create CUDA stream
    cudaStream_t stream;

    checkCuda(
        cudaStreamCreate(&stream),
        "Create CUDA stream"
    );


    // Create timing events
    cudaEvent_t start;
    cudaEvent_t stop;

    checkCuda(cudaEventCreate(&start), "Create start event");
    checkCuda(cudaEventCreate(&stop), "Create stop event");


    // Create CSV output
    std::ofstream csv(
        "experiments/02-gpu-memory-management/results/memory_transfer.csv"
    );

    if (!csv)
    {
        std::cerr << "Unable to create benchmark CSV.\n";
        return EXIT_FAILURE;
    }

    csv << "elements,bytes,h2d_ms,kernel_ms,d2h_ms,"
           "end_to_end_ms,validation_errors\n";


    // Benchmark different workloads
    const std::vector<std::size_t> workloads = {
        1'000'000,
        5'000'000,
        10'000'000
    };

    for (std::size_t N : workloads)
    {
        runBenchmark(
            N,
            stream,
            start,
            stop,
            csv
        );
    }


    // Release CUDA resources
    checkCuda(cudaEventDestroy(start), "Destroy start event");
    checkCuda(cudaEventDestroy(stop), "Destroy stop event");
    checkCuda(cudaStreamDestroy(stream), "Destroy CUDA stream");


    std::cout << "\nBenchmark results saved to:\n";

    std::cout
        << "experiments/02-gpu-memory-management/results/memory_transfer.csv\n";

    return EXIT_SUCCESS;
}