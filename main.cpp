#include <iostream>
#include <vector>
#include <thread>

/*
Mental model for writing kernels:
The purpose of the kernel is to perform the core computation itself. Think of it like:
NumPy Vec addition: There's the "core" kernel which is performing the vec addition itself, but the NumPy function might have additional layers of processing for ease of syntax, etc.
*/

// Vector Addition
void vector_add(const float *a, const float *b, float *c, int n)
{
    for (int i = 0; i < n; i++)
    {
        c[i] = a[i] + b[i];
    }
};

// SAXPY
void saxpy(const float *x, const float a, float *y, int n)
{
    for (int i = 0; i < n; i++)
    {
        y[i] = a * x[i] + y[i];
    }
};

// Reduction Sum Serial
void reduction_sum_serial(const float *x, int n, float *res)
{
    float sum = 0.0f;
    for (int i = 0; i < n; i++)
    {
        sum += x[i];
    }

    *res = sum;
};

void chunked_reduction_sum(const float *x, int n, int chunks, float *res)
{
    if (chunks == 0)
    {
        reduction_sum_serial(x, n, res);
        return;
    }

    // Allocate chunks number of 0 float
    std::vector<float> partial_sums(chunks, 0.0f);

    // Calculate base, remainders
    int base = n / chunks;
    int remainder = n % chunks;

    // Init chunk sizes, start
    int chunk_size;
    int start = 0;

    // Initialize vector to hold each worker thread
    std::vector<std::thread> threads;

    for (int i = 0; i < chunks; i++)
    {
        start = i * base + std::min(i, remainder);
        if (i < remainder)
            chunk_size = base + 1;
        else
            chunk_size = base;

        // Start thread, and add it to the threads vector
        // Pass address of the corresponding partial_sums memory block
        threads.emplace_back(reduction_sum_serial, x + start, chunk_size, &partial_sums[i]);
    }
    for (int i = 0; i < chunks; i++)
        if (threads[i].joinable())
            threads[i].join();
    float sum = 0.0f;
    for (int i = 0; i < chunks; i++)
        sum += partial_sums[i];
    *res = sum;
};

// Kernels frequently designed with output pointer style

/*
For:
Matrix A of M x K
Matrix B of K x N
Matrix C of M x N
*/
void matmul_serial(const float *A, const float *B, float *C, int M, int N, int K) // Using Row major layout
{
    for (int r = 0; r < M; r++)
    {
        for (int c = 0; c < N; c++)
        {
            float sum = 0.0f;
            for (int k = 0; k < K; k++)
            {
                sum += A[r * K + k] * B[k * N + c];
            }
            C[r * N + c] = sum;
        }
    }
};

void matmul_worker(const float *A, const float *B, float *C, int M, int N, int K, int row_start, int row_end)
{
    for (int r = row_start; r < row_end; r++)
    {
        for (int c = 0; c < N; c++)
        {
            float sum = 0.0f;
            for (int k = 0; k < K; k++)
            {
                sum += A[r * K + k] * B[k * N + c];
            }
            C[r * N + c] = sum;
        }
    }
};

void matmul_parallel(const float *A, const float *B, float *C, int M, int N, int K, int num_threads)
{
    if (num_threads == 0)
    {
        matmul_serial(A, B, C, M, N, K);
        return;
    };
    std::vector<std::thread> threads;

    int base = M / num_threads;
    int remainder = M % num_threads;

    for (int i = 0; i < num_threads; i++)
    {
        int row_start = i * base + std::min(i, remainder);
        int rows;
        if (i < remainder)
            rows = base + 1;
        else
            rows = base;
        int row_end = row_start + rows;
        threads.emplace_back(matmul_worker, A, B, C, M, N, K, row_start, row_end);
    }
    for (int i = 0; i < num_threads; i++)
    {
        if (threads[i].joinable())
            threads[i].join();
    }
};