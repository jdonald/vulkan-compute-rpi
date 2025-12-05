#include <vulkan/vulkan.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <cstring>
#include <chrono>
#include <cmath>

// Matrix dimensions
const uint32_t M = 512;  // rows of A
const uint32_t N = 512;  // cols of A / rows of B
const uint32_t P = 512;  // cols of B

// Benchmark iterations
const uint32_t NUM_ITERATIONS = 5;

struct PushConstants {
    uint32_t M;
    uint32_t N;
    uint32_t P;
};

// Helper function to read shader file
std::vector<char> readFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file: " + filename);
    }
    size_t fileSize = (size_t)file.tellg();
    std::vector<char> buffer(fileSize);
    file.seekg(0);
    file.read(buffer.data(), fileSize);
    file.close();
    return buffer;
}

// CPU matrix multiplication
void cpuMatMul(const std::vector<float>& A, const std::vector<float>& B,
               std::vector<float>& C, uint32_t M, uint32_t N, uint32_t P) {
    for (uint32_t i = 0; i < M; i++) {
        for (uint32_t j = 0; j < P; j++) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < N; k++) {
                sum += A[i * N + k] * B[k * P + j];
            }
            C[i * P + j] = sum;
        }
    }
}

// Verify results match
bool verifyResults(const std::vector<float>& gpuResult, const std::vector<float>& cpuResult, float epsilon = 1e-3f) {
    if (gpuResult.size() != cpuResult.size()) return false;
    for (size_t i = 0; i < gpuResult.size(); i++) {
        if (std::abs(gpuResult[i] - cpuResult[i]) > epsilon) {
            std::cerr << "Mismatch at index " << i << ": GPU=" << gpuResult[i]
                      << " CPU=" << cpuResult[i] << std::endl;
            return false;
        }
    }
    return true;
}

// Calculate statistics from timing samples
struct BenchmarkStats {
    double min;
    double max;
    double avg;
    double total;
};

BenchmarkStats calculateStats(const std::vector<double>& times) {
    BenchmarkStats stats;
    stats.total = 0.0;
    stats.min = times[0];
    stats.max = times[0];

    for (double time : times) {
        stats.total += time;
        if (time < stats.min) stats.min = time;
        if (time > stats.max) stats.max = time;
    }

    stats.avg = stats.total / times.size();
    return stats;
}

int main() {
    try {
        std::cout << "Vulkan Matrix Multiplication Benchmark\n";
        std::cout << "Matrix dimensions: A[" << M << "x" << N << "] * B["
                  << N << "x" << P << "] = C[" << M << "x" << P << "]\n";
        std::cout << "Benchmark iterations: " << NUM_ITERATIONS << "\n\n";

        // Initialize matrices
        std::vector<float> A(M * N);
        std::vector<float> B(N * P);
        std::vector<float> C_gpu(M * P, 0.0f);
        std::vector<float> C_cpu(M * P, 0.0f);

        // Fill with test data
        for (uint32_t i = 0; i < M * N; i++) A[i] = static_cast<float>(i % 100) / 10.0f;
        for (uint32_t i = 0; i < N * P; i++) B[i] = static_cast<float>(i % 100) / 10.0f;

        // === VULKAN INITIALIZATION ===

        // Create instance
        VkApplicationInfo appInfo = {};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "Matrix Multiply";
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.pEngineName = "No Engine";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.apiVersion = VK_API_VERSION_1_0;

        VkInstanceCreateInfo createInfo = {};
        createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        createInfo.pApplicationInfo = &appInfo;

        VkInstance instance;
        if (vkCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create Vulkan instance");
        }
        std::cout << "Created Vulkan instance\n";

        // Find physical device
        uint32_t deviceCount = 0;
        vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
        if (deviceCount == 0) {
            throw std::runtime_error("No Vulkan-capable devices found");
        }

        std::vector<VkPhysicalDevice> devices(deviceCount);
        vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());
        VkPhysicalDevice physicalDevice = devices[0];

        VkPhysicalDeviceProperties deviceProperties;
        vkGetPhysicalDeviceProperties(physicalDevice, &deviceProperties);
        std::cout << "Using device: " << deviceProperties.deviceName << "\n";

        // Find compute queue family
        uint32_t queueFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, nullptr);
        std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, queueFamilies.data());

        uint32_t computeQueueFamily = UINT32_MAX;
        for (uint32_t i = 0; i < queueFamilyCount; i++) {
            if (queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                computeQueueFamily = i;
                break;
            }
        }
        if (computeQueueFamily == UINT32_MAX) {
            throw std::runtime_error("No compute queue family found");
        }

        // Create logical device
        float queuePriority = 1.0f;
        VkDeviceQueueCreateInfo queueCreateInfo = {};
        queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueCreateInfo.queueFamilyIndex = computeQueueFamily;
        queueCreateInfo.queueCount = 1;
        queueCreateInfo.pQueuePriorities = &queuePriority;

        VkDeviceCreateInfo deviceCreateInfo = {};
        deviceCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        deviceCreateInfo.queueCreateInfoCount = 1;
        deviceCreateInfo.pQueueCreateInfos = &queueCreateInfo;

        VkDevice device;
        if (vkCreateDevice(physicalDevice, &deviceCreateInfo, nullptr, &device) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create logical device");
        }

        VkQueue computeQueue;
        vkGetDeviceQueue(device, computeQueueFamily, 0, &computeQueue);
        std::cout << "Created logical device and compute queue\n";

        // === BUFFER CREATION ===

        VkDeviceSize bufferSizeA = M * N * sizeof(float);
        VkDeviceSize bufferSizeB = N * P * sizeof(float);
        VkDeviceSize bufferSizeC = M * P * sizeof(float);

        auto createBuffer = [&](VkDeviceSize size, VkBufferUsageFlags usage,
                                VkMemoryPropertyFlags properties, VkBuffer& buffer, VkDeviceMemory& memory) {
            VkBufferCreateInfo bufferInfo = {};
            bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufferInfo.size = size;
            bufferInfo.usage = usage;
            bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            if (vkCreateBuffer(device, &bufferInfo, nullptr, &buffer) != VK_SUCCESS) {
                throw std::runtime_error("Failed to create buffer");
            }

            VkMemoryRequirements memRequirements;
            vkGetBufferMemoryRequirements(device, buffer, &memRequirements);

            VkPhysicalDeviceMemoryProperties memProperties;
            vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProperties);

            uint32_t memoryTypeIndex = UINT32_MAX;
            for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
                if ((memRequirements.memoryTypeBits & (1 << i)) &&
                    (memProperties.memoryTypes[i].propertyFlags & properties) == properties) {
                    memoryTypeIndex = i;
                    break;
                }
            }
            if (memoryTypeIndex == UINT32_MAX) {
                throw std::runtime_error("Failed to find suitable memory type");
            }

            VkMemoryAllocateInfo allocInfo = {};
            allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocInfo.allocationSize = memRequirements.size;
            allocInfo.memoryTypeIndex = memoryTypeIndex;

            if (vkAllocateMemory(device, &allocInfo, nullptr, &memory) != VK_SUCCESS) {
                throw std::runtime_error("Failed to allocate buffer memory");
            }

            vkBindBufferMemory(device, buffer, memory, 0);
        };

        VkBuffer bufferA, bufferB, bufferC;
        VkDeviceMemory memoryA, memoryB, memoryC;

        createBuffer(bufferSizeA, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     bufferA, memoryA);
        createBuffer(bufferSizeB, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     bufferB, memoryB);
        createBuffer(bufferSizeC, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     bufferC, memoryC);

        std::cout << "Created buffers\n";

        // Copy data to buffers
        void* data;
        vkMapMemory(device, memoryA, 0, bufferSizeA, 0, &data);
        memcpy(data, A.data(), bufferSizeA);
        vkUnmapMemory(device, memoryA);

        vkMapMemory(device, memoryB, 0, bufferSizeB, 0, &data);
        memcpy(data, B.data(), bufferSizeB);
        vkUnmapMemory(device, memoryB);

        // === DESCRIPTOR SET LAYOUT ===

        VkDescriptorSetLayoutBinding bindings[3] = {};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo layoutInfo = {};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = 3;
        layoutInfo.pBindings = bindings;

        VkDescriptorSetLayout descriptorSetLayout;
        if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &descriptorSetLayout) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create descriptor set layout");
        }

        // === DESCRIPTOR POOL AND SET ===

        VkDescriptorPoolSize poolSize = {};
        poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSize.descriptorCount = 3;

        VkDescriptorPoolCreateInfo poolInfo = {};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;
        poolInfo.maxSets = 1;

        VkDescriptorPool descriptorPool;
        if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create descriptor pool");
        }

        VkDescriptorSetAllocateInfo allocInfo = {};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = descriptorPool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &descriptorSetLayout;

        VkDescriptorSet descriptorSet;
        if (vkAllocateDescriptorSets(device, &allocInfo, &descriptorSet) != VK_SUCCESS) {
            throw std::runtime_error("Failed to allocate descriptor set");
        }

        // Update descriptor set
        VkDescriptorBufferInfo bufferInfoA = {};
        bufferInfoA.buffer = bufferA;
        bufferInfoA.offset = 0;
        bufferInfoA.range = bufferSizeA;

        VkDescriptorBufferInfo bufferInfoB = {};
        bufferInfoB.buffer = bufferB;
        bufferInfoB.offset = 0;
        bufferInfoB.range = bufferSizeB;

        VkDescriptorBufferInfo bufferInfoC = {};
        bufferInfoC.buffer = bufferC;
        bufferInfoC.offset = 0;
        bufferInfoC.range = bufferSizeC;

        VkWriteDescriptorSet descriptorWrites[3] = {};
        descriptorWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptorWrites[0].dstSet = descriptorSet;
        descriptorWrites[0].dstBinding = 0;
        descriptorWrites[0].dstArrayElement = 0;
        descriptorWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        descriptorWrites[0].descriptorCount = 1;
        descriptorWrites[0].pBufferInfo = &bufferInfoA;

        descriptorWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptorWrites[1].dstSet = descriptorSet;
        descriptorWrites[1].dstBinding = 1;
        descriptorWrites[1].dstArrayElement = 0;
        descriptorWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        descriptorWrites[1].descriptorCount = 1;
        descriptorWrites[1].pBufferInfo = &bufferInfoB;

        descriptorWrites[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptorWrites[2].dstSet = descriptorSet;
        descriptorWrites[2].dstBinding = 2;
        descriptorWrites[2].dstArrayElement = 0;
        descriptorWrites[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        descriptorWrites[2].descriptorCount = 1;
        descriptorWrites[2].pBufferInfo = &bufferInfoC;

        vkUpdateDescriptorSets(device, 3, descriptorWrites, 0, nullptr);

        // === COMPUTE PIPELINE ===

        auto shaderCode = readFile("matmul.spv");

        VkShaderModuleCreateInfo shaderModuleInfo = {};
        shaderModuleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        shaderModuleInfo.codeSize = shaderCode.size();
        shaderModuleInfo.pCode = reinterpret_cast<const uint32_t*>(shaderCode.data());

        VkShaderModule shaderModule;
        if (vkCreateShaderModule(device, &shaderModuleInfo, nullptr, &shaderModule) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create shader module");
        }

        VkPushConstantRange pushConstantRange = {};
        pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushConstantRange.offset = 0;
        pushConstantRange.size = sizeof(PushConstants);

        VkPipelineLayoutCreateInfo pipelineLayoutInfo = {};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;
        pipelineLayoutInfo.pushConstantRangeCount = 1;
        pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;

        VkPipelineLayout pipelineLayout;
        if (vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create pipeline layout");
        }

        VkPipelineShaderStageCreateInfo shaderStageInfo = {};
        shaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        shaderStageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        shaderStageInfo.module = shaderModule;
        shaderStageInfo.pName = "main";

        VkComputePipelineCreateInfo pipelineInfo = {};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage = shaderStageInfo;
        pipelineInfo.layout = pipelineLayout;

        VkPipeline pipeline;
        if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create compute pipeline");
        }

        std::cout << "Created compute pipeline\n";

        // === COMMAND BUFFER ===

        VkCommandPoolCreateInfo poolCreateInfo = {};
        poolCreateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolCreateInfo.queueFamilyIndex = computeQueueFamily;

        VkCommandPool commandPool;
        if (vkCreateCommandPool(device, &poolCreateInfo, nullptr, &commandPool) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create command pool");
        }

        VkCommandBufferAllocateInfo cmdBufferAllocInfo = {};
        cmdBufferAllocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cmdBufferAllocInfo.commandPool = commandPool;
        cmdBufferAllocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cmdBufferAllocInfo.commandBufferCount = 1;

        VkCommandBuffer commandBuffer;
        if (vkAllocateCommandBuffers(device, &cmdBufferAllocInfo, &commandBuffer) != VK_SUCCESS) {
            throw std::runtime_error("Failed to allocate command buffer");
        }

        VkCommandBufferBeginInfo beginInfo = {};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = 0;  // Command buffer will be reused sequentially

        vkBeginCommandBuffer(commandBuffer, &beginInfo);

        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);

        PushConstants pushConstants = {M, N, P};
        vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                          0, sizeof(PushConstants), &pushConstants);

        uint32_t groupCountX = (P + 15) / 16;
        uint32_t groupCountY = (M + 15) / 16;
        vkCmdDispatch(commandBuffer, groupCountX, groupCountY, 1);

        vkEndCommandBuffer(commandBuffer);

        // === CPU WARMUP ===
        // Warmup the CPU to trigger frequency scaling before benchmarking
        // This ensures fair comparison between GPU and CPU performance
        std::cout << "\nWarming up CPU...\n";
        std::vector<float> C_warmup(M * P, 0.0f);
        cpuMatMul(A, B, C_warmup, M, N, P);
        std::cout << "CPU warmup complete\n";

        // === GPU EXECUTION ===

        std::cout << "\n=== GPU EXECUTION ===\n";
        std::cout << "Running " << NUM_ITERATIONS << " iterations...\n";

        VkFence fence;
        VkFenceCreateInfo fenceInfo = {};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        vkCreateFence(device, &fenceInfo, nullptr, &fence);

        VkSubmitInfo submitInfo = {};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &commandBuffer;

        std::vector<double> gpuTimes;
        gpuTimes.reserve(NUM_ITERATIONS);

        for (uint32_t iter = 0; iter < NUM_ITERATIONS; iter++) {
            // Reset command buffer for reuse (except first iteration)
            if (iter > 0) {
                vkResetCommandBuffer(commandBuffer, 0);

                // Re-record the command buffer
                vkBeginCommandBuffer(commandBuffer, &beginInfo);
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
                PushConstants pushConstants = {M, N, P};
                vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                  0, sizeof(PushConstants), &pushConstants);
                uint32_t groupCountX = (P + 15) / 16;
                uint32_t groupCountY = (M + 15) / 16;
                vkCmdDispatch(commandBuffer, groupCountX, groupCountY, 1);
                vkEndCommandBuffer(commandBuffer);
            }

            auto gpuStart = std::chrono::high_resolution_clock::now();

            if (vkQueueSubmit(computeQueue, 1, &submitInfo, fence) != VK_SUCCESS) {
                throw std::runtime_error("Failed to submit compute command buffer");
            }

            vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);

            auto gpuEnd = std::chrono::high_resolution_clock::now();
            double gpuTime = std::chrono::duration<double, std::milli>(gpuEnd - gpuStart).count();
            gpuTimes.push_back(gpuTime);
            std::cout << "  Iteration " << (iter + 1) << ": " << gpuTime << " ms\n";

            // Reset fence for next iteration
            vkResetFences(device, 1, &fence);
        }

        // Read back results from last iteration
        vkMapMemory(device, memoryC, 0, bufferSizeC, 0, &data);
        memcpy(C_gpu.data(), data, bufferSizeC);
        vkUnmapMemory(device, memoryC);

        // Calculate statistics
        BenchmarkStats gpuStats = calculateStats(gpuTimes);

        std::cout << "GPU execution time - Min: " << gpuStats.min << " ms, "
                  << "Max: " << gpuStats.max << " ms, "
                  << "Avg: " << gpuStats.avg << " ms\n";
        double gpuGFlops = (2.0 * M * N * P) / (gpuStats.avg * 1e6);
        std::cout << "GPU performance (avg): " << gpuGFlops << " GFLOPS\n";

        // === CPU EXECUTION ===

        std::cout << "\n=== CPU EXECUTION ===\n";
        std::cout << "Running " << NUM_ITERATIONS << " iterations...\n";

        std::vector<double> cpuTimes;
        cpuTimes.reserve(NUM_ITERATIONS);

        for (uint32_t iter = 0; iter < NUM_ITERATIONS; iter++) {
            auto cpuStart = std::chrono::high_resolution_clock::now();
            cpuMatMul(A, B, C_cpu, M, N, P);
            auto cpuEnd = std::chrono::high_resolution_clock::now();

            double cpuTime = std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();
            cpuTimes.push_back(cpuTime);
            std::cout << "  Iteration " << (iter + 1) << ": " << cpuTime << " ms\n";
        }

        // Calculate statistics
        BenchmarkStats cpuStats = calculateStats(cpuTimes);

        std::cout << "CPU execution time - Min: " << cpuStats.min << " ms, "
                  << "Max: " << cpuStats.max << " ms, "
                  << "Avg: " << cpuStats.avg << " ms\n";
        double cpuGFlops = (2.0 * M * N * P) / (cpuStats.avg * 1e6);
        std::cout << "CPU performance (avg): " << cpuGFlops << " GFLOPS\n";

        // === COMPARISON ===

        std::cout << "\n=== COMPARISON ===\n";
        std::cout << "Speedup: " << (cpuStats.avg / gpuStats.avg) << "x\n";

        if (verifyResults(C_gpu, C_cpu)) {
            std::cout << "Results verified: GPU and CPU outputs match!\n";
        } else {
            std::cerr << "ERROR: GPU and CPU results do not match!\n";
        }

        // === CLEANUP ===

        vkDestroyFence(device, fence, nullptr);
        vkDestroyCommandPool(device, commandPool, nullptr);
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        vkDestroyShaderModule(device, shaderModule, nullptr);
        vkDestroyDescriptorPool(device, descriptorPool, nullptr);
        vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
        vkDestroyBuffer(device, bufferA, nullptr);
        vkDestroyBuffer(device, bufferB, nullptr);
        vkDestroyBuffer(device, bufferC, nullptr);
        vkFreeMemory(device, memoryA, nullptr);
        vkFreeMemory(device, memoryB, nullptr);
        vkFreeMemory(device, memoryC, nullptr);
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);

        std::cout << "\nCleanup complete\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
