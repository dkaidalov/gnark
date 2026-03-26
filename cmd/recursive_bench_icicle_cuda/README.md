# Recursive Groth16 Benchmark with ICICLE GPU Acceleration

Benchmarks **Groth16/BN254 -> Groth16/BLS12-381** recursive proof verification
using the [ICICLE](https://github.com/ingonyama-zk/icicle-gnark) CUDA backend
for GPU-accelerated proving.

## What it does

1. Generates an inner Groth16/BN254 proof for a trivial circuit (P*Q=N)
2. Compiles an outer circuit that verifies the BN254 proof using emulated pairing over BLS12-381
3. Runs Groth16 Setup and Prove on the GPU via ICICLE
4. Verifies the outer proof (CPU)
5. Runs a tamper test to confirm the recursive verification is real

## Prerequisites

- **Linux** (or WSL2 on Windows) — ICICLE CUDA backend requires Linux
- **NVIDIA GPU** with CUDA support
- **CUDA Toolkit** installed (https://developer.nvidia.com/cuda-downloads)
- **Go 1.25+**
- **GCC** and **CMake**

## Building icicle-gnark CUDA libraries

Clone and build the icicle-gnark CUDA libraries:

```bash
git clone https://github.com/ingonyama-zk/icicle-gnark.git /tmp/icicle-gnark
cd /tmp/icicle-gnark/wrappers/golang

# Build for both curves (sudo might be needed to install libraries system-wide)
sudo ./build.sh -curve=all
sudo ldconfig

# Install the shared libraries system-wide (if not installed by build.sh)
cd ../../icicle/build
sudo cmake --install .
sudo ldconfig
```

### Missing curves

The icicle-gnark Go bindings link against all curves by default. If you get linker
errors like `cannot find -licicle_field_bls12_377`, make sure to build and install all curves.

### ICICLE backend not found at runtime

If you get `EIcicleError.BackendLoadFailed`, set the backend directory before launching the benchmark:

```bash
export ICICLE_BACKEND_INSTALL_DIR=/usr/local/lib
```

## Running the benchmark

```bash
cd /path/to/gnark
export ICICLE_BACKEND_INSTALL_DIR=/usr/local/lib
go run -tags=icicle ./cmd/recursive_bench_icicle_cuda/
```

The `-tags=icicle` build tag is required — without it the program will not compile.