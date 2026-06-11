# C++ ML Kernels Mini-Assignment

## Goal

Refresh practical C++ by implementing the CPU versions of common ML/GPU kernels before porting them to CUDA and Triton. The point is not to build a full framework. The point is to get comfortable with memory layout, loops, numerical behavior, benchmarking, and clean C++ interfaces.

Work in plain C++ first. Use documentation and targeted questions when blocked. Keep the code simple, measurable, and easy to compare against a reference implementation.

## Rules

- Use C++17 or newer.
- Use `std::vector<float>` for storage at first.
- Expose kernel functions through simple signatures.
- Keep reference implementations separate from optimized versions.
- Add basic correctness checks with tolerances for floating-point results.
- Time each kernel with `std::chrono`.
- Print input shape, runtime, and simple throughput/bandwidth numbers where applicable.
- Avoid external dependencies for the first pass.

## Suggested Structure

```text
cpp_ml_kernels/
  README.md
  Makefile or CMakeLists.txt
  include/
    kernels.hpp
    benchmark.hpp
  src/
    main.cpp
    kernels_ref.cpp
    kernels_opt.cpp
    benchmark.cpp
  tests/
    test_kernels.cpp
```

## Kernels To Implement

### 1. Vector Add

Implement:

```cpp
C[i] = A[i] + B[i]
```

Requirements:

- Support arbitrary vector length `N`.
- Compare against a reference implementation.
- Report effective memory bandwidth.

Focus:

- Basic loops
- Function signatures
- Contiguous memory
- Timing overhead

### 2. SAXPY

Implement:

```cpp
Y[i] = alpha * X[i] + Y[i]
```

Requirements:

- Support arbitrary vector length `N`.
- Test several values of `alpha`.
- Report runtime and bandwidth.

Focus:

- Scalar parameters
- In-place update semantics
- Floating-point tolerance

### 3. Reduction Sum

Implement:

```cpp
out = sum(X)
```

Requirements:

- Implement a simple serial version.
- Implement at least one improved CPU version, such as chunked partial sums.
- Compare numerical differences across versions.

Focus:

- Accumulation order
- Numerical error
- Parallelization-ready structure

### 4. Matrix Multiply

Implement:

```cpp
C[M, N] = A[M, K] @ B[K, N]
```

Requirements:

- Use row-major layout.
- Implement a naive triple-loop version.
- Implement one cache-aware version, such as loop reordering or tiling.
- Test small and medium shapes.

Focus:

- Indexing
- Memory layout
- Cache locality
- Arithmetic intensity

### 5. Softmax

Implement row-wise softmax:

```cpp
Y[row, col] = exp(X[row, col] - max(row)) / sum(exp(X[row, :] - max(row)))
```

Requirements:

- Use the numerically stable max-subtraction form.
- Support shape `[batch, features]`.
- Verify each output row sums close to `1.0`.

Focus:

- Numerical stability
- Multiple passes over memory
- ML-relevant kernel structure

### 6. LayerNorm

Implement row-wise layer normalization:

```cpp
Y[row, col] = gamma[col] * (X[row, col] - mean(row)) / sqrt(var(row) + eps) + beta[col]
```

Requirements:

- Support shape `[batch, hidden]`.
- Implement with `gamma` and `beta`.
- Test against a simple reference version.

Focus:

- Reductions inside each row
- Reuse of intermediate values
- ML operator structure

### 7. 2D Convolution

Implement a simple 2D convolution:

```cpp
Y[n, oc, oh, ow] = sum_{ic, kh, kw} X[n, ic, ih, iw] * W[oc, ic, kh, kw]
```

Requirements:

- Start with batch size `1`.
- Use NCHW layout.
- Support stride `1` and no padding for the first version.
- Add padding only after the base version works.

Focus:

- Multi-dimensional indexing
- Layout conventions
- Nested loops
- Reuse patterns

## Stretch Kernels

Do these only after the core kernels are working.

- ReLU / GELU
- Dropout mask application
- Embedding lookup
- Transpose
- Batched matrix multiply
- Attention score computation: `Q @ K^T`
- Full scaled dot-product attention

## Deliverables

By the end, you should have:

- Correct CPU implementations of the core kernels.
- A simple benchmark runner.
- A few correctness tests.
- Notes on which kernels are memory-bound vs compute-bound.
- Notes on which loops or memory accesses will matter when porting to CUDA.

## Exit Criteria Before CUDA

Move to CUDA once you can:

- Explain the indexing for each kernel.
- Identify the main memory reads/writes.
- Estimate whether a kernel is mostly memory-bound or compute-bound.
- Benchmark the CPU implementation consistently.
- Write a clear reference implementation before optimizing.
- Explain where parallelism exists in each kernel.

Do not over-optimize the CPU versions. The goal is to build enough understanding to make the CUDA version meaningful.
