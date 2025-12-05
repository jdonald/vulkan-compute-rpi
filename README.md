# Vulkan Compute on Raspberry Pi

A matrix multiplication benchmark using Vulkan compute shaders on Raspberry Pi hardware.

## Overview

This program multiplies test matrices using Vulkan compute shaders and compares GPU performance against CPU implementation. It is designed to work with the VideoCore VI (VC6) GPU architecture via Mesa drivers on Raspberry Pi 4.

## How It Works

The program executes in two phases:

1. **GPU Computation**: Performs matrix multiplication using Vulkan compute shaders on the Raspberry Pi's GPU multiple times (default: 5 iterations), then prints performance statistics (min, max, average)
2. **CPU Computation**: Performs the same matrix multiplication on the CPU using the same input data for the same number of iterations, then prints performance statistics for comparison

This allows direct comparison of GPU vs CPU performance for compute workloads on Raspberry Pi hardware. Multiple iterations provide more reliable benchmark results.

## Requirements

- Raspberry Pi 4 (or newer with VC6 GPU)
- Mesa drivers with Vulkan support (V3DV driver)
- Vulkan SDK or development headers
- C++17 compatible compiler (GCC 7+ or Clang 5+)

## Installation

Install the required Vulkan headers, libraries, drivers, and build tools:

```bash
sudo apt update
sudo apt install libvulkan-dev mesa-vulkan-drivers vulkan-tools glslang-tools build-essential
```

Verify Vulkan is working:

```bash
vulkaninfo | head -20
```

You should see the V3DV driver listed for the Raspberry Pi GPU.

## Building

Build the project using make:

```bash
make
```

This will:
1. Compile the compute shader (`matmul.comp`) to SPIR-V bytecode (`matmul.spv`)
2. Compile and link the C++ source code with Vulkan libraries

## Running

Execute the benchmark:

```bash
./matmul
```

Or use the convenience target:

```bash
make run
```

The program will output performance statistics for both GPU and CPU execution, followed by verification that the results match.

The program includes a CPU warmup phase to trigger frequency scaling before benchmarking, ensuring consistent performance measurements.

## Sample Output

Example output from a Raspberry Pi 4:

```
=== GPU EXECUTION ===
Running 5 iterations...
  Iteration 1: 295.755 ms
  Iteration 2: 289.868 ms
  Iteration 3: 291.33 ms
  Iteration 4: 291.174 ms
  Iteration 5: 291.364 ms
GPU execution time - Min: 289.868 ms, Max: 295.755 ms, Avg: 291.898 ms
GPU performance (avg): 0.919619 GFLOPS

=== CPU EXECUTION ===
Running 5 iterations...
  Iteration 1: 2589.31 ms
  Iteration 2: 2481.18 ms
  Iteration 3: 2479.83 ms
  Iteration 4: 2108.57 ms
  Iteration 5: 2000.9 ms
CPU execution time - Min: 2000.9 ms, Max: 2589.31 ms, Avg: 2331.96 ms
CPU performance (avg): 0.115112 GFLOPS

=== COMPARISON ===
Speedup: 7.98893x
```

This demonstrates the GPU achieving approximately 8x speedup over CPU for 512x512 matrix multiplication on Raspberry Pi 4 hardware.

## CPU Governor Settings (Optional)

For maximum benchmark consistency, you can manually set the CPU governor to performance mode. This locks the CPU at maximum frequency and prevents dynamic frequency scaling during benchmarking.

**Check current governor:**
```bash
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
```

**Set all cores to performance mode:**
```bash
for cpu in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    echo performance | sudo tee $cpu
done
```

**Set back to default (ondemand or schedutil):**
```bash
for cpu in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    echo ondemand | sudo tee $cpu
done
```

**Note:** Performance mode increases power consumption and heat generation. The built-in CPU warmup routine is usually sufficient for accurate benchmarking without requiring manual governor changes.

## License

MIT License - see LICENSE file for details.
