# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Vulkan compute project targeting Raspberry Pi. The project uses Vulkan for GPU-accelerated compute workloads on Raspberry Pi hardware.

## Build System

This project uses Make as the build system.

### Build Commands

- `make` - Compiles shader to SPIR-V and builds the executable
- `make clean` - Removes compiled binaries and shader bytecode
- `make run` - Builds and runs the benchmark

### Build Process

1. Shader compilation: `matmul.comp` → `matmul.spv` using `glslangValidator -V`
2. C++ compilation: `main.cpp` → `matmul` executable using C++17 standard, linked with `-lvulkan`

The project requires C++17 (`-std=c++17` flag in Makefile).

## Dependencies

Install all dependencies with:
```bash
sudo apt install libvulkan-dev mesa-vulkan-drivers vulkan-tools glslang-tools build-essential
```

Required packages:
- `libvulkan-dev` - Vulkan headers and development libraries
- `mesa-vulkan-drivers` - V3DV Vulkan driver for Raspberry Pi 4+
- `vulkan-tools` - Utilities like `vulkaninfo` for testing
- `glslang-tools` - Provides `glslangValidator` for shader compilation
- `build-essential` - GCC/G++ compiler and make

## Code Structure

### Files

- `main.cpp` - Main program implementing Vulkan compute and CPU benchmark
- `matmul.comp` - GLSL compute shader for matrix multiplication
- `Makefile` - Build configuration
- `README.md` - User documentation
- `CLAUDE.md` - This file

### Program Architecture

The program in `main.cpp` follows this flow:

1. **Matrix Initialization**: Creates test matrices A (MxN) and B (NxP), defaults to 512x512
2. **Vulkan Setup**:
   - Creates Vulkan instance and selects physical device
   - Finds compute queue family
   - Creates logical device and command queue
3. **Buffer Management**:
   - Creates 3 storage buffers (A, B, C) with HOST_VISIBLE memory
   - Copies input matrices to GPU-visible memory
4. **Pipeline Setup**:
   - Loads compiled shader (`matmul.spv`)
   - Creates descriptor set layout with 3 storage buffer bindings
   - Creates compute pipeline with push constants for matrix dimensions
5. **CPU Warmup**:
   - Runs one CPU matrix multiplication before benchmarking
   - Triggers CPU frequency scaling to ensure consistent benchmark results
   - Prevents artificial slowdown from CPU starting at low frequency
6. **GPU Execution**:
   - Records command buffer with compute dispatch (re-recorded for each iteration)
   - Runs NUM_ITERATIONS times (default: 5)
   - Dispatches work groups in 16x16 tiles
   - Uses fence for synchronization with reset between iterations
   - Measures execution time for each iteration
   - Calculates min, max, and average times
7. **CPU Execution**:
   - Runs naive triple-loop matrix multiplication
   - Executes NUM_ITERATIONS times (default: 5)
   - Measures execution time for each iteration
   - Calculates min, max, and average times
8. **Verification**: Compares GPU and CPU results for correctness
9. **Cleanup**: Destroys all Vulkan objects

### Compute Shader (`matmul.comp`)

- Work group size: 16x16 threads
- Each thread computes one element of the output matrix
- Uses push constants for matrix dimensions (M, N, P)
- Reads from buffers A and B, writes to buffer C
- Standard row-major matrix multiplication algorithm

## Architecture Considerations

### Vulkan on Raspberry Pi
- Raspberry Pi 4 uses the VideoCore VI (VC6) GPU with V3DV driver (Mesa)
- Shared memory architecture: GPU and CPU share the same physical RAM
- HOST_VISIBLE memory is used for efficient data sharing without explicit transfers
- Compute capabilities are limited compared to desktop GPUs
- Work group sizes should be kept reasonable (16x16 is a safe choice)

### Performance Notes

- The CPU implementation is a naive triple-loop multiplication (not optimized)
- GPU performance depends on matrix size and memory bandwidth
- For small matrices, CPU may be faster due to dispatch overhead
- Larger matrices (512x512+) typically show GPU advantages
- Results include GFLOPS calculations and speedup ratios
- Multiple iterations (default 5) provide statistical reliability (min/max/avg)

### Configuration

To adjust benchmark parameters, modify constants at the top of `main.cpp`:
- `M`, `N`, `P` - Matrix dimensions (default: 512x512 * 512x512)
- `NUM_ITERATIONS` - Number of benchmark runs (default: 5)
