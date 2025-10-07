
// High-performance C++ header for neural network operations
#ifndef PERFORMANCE_OPS_H
#define PERFORMANCE_OPS_H

#include <vector>
#include <memory>
#include <chrono>

class PerformanceOptimizedInference {
public:
    PerformanceOptimizedInference(const std::string& model_path);
    ~PerformanceOptimizedInference();

    bool initialize(int batch_size, int input_channels, int height, int width);
    std::vector<float> inference(const std::vector<float>& input_data);
    std::vector<std::vector<float>> batch_inference(const std::vector<std::vector<float>>& batch_inputs);

    struct PerformanceMetrics {
        double execution_time_ms;
        size_t memory_usage_bytes;
        size_t peak_memory_bytes;
    };

    PerformanceMetrics get_performance_metrics() const;

private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

class OptimizedConvOps {
public:
    // SIMD-optimized 2D convolution
    static void conv2d_optimized(
        const float* input, const float* kernel, float* output,
        int batch_size, int in_channels, int out_channels,
        int input_height, int input_width, int kernel_size, int stride, int padding
    );

    // ARM NEON optimized operations
    static void conv2d_neon(
        const float* input, const float* kernel, float* output,
        int batch_size, int in_channels, int out_channels,
        int input_height, int input_width, int kernel_size
    );

    // Quantized convolution for INT8 models
    static void conv2d_quantized(
        const int8_t* input, const int8_t* kernel, int32_t* output,
        const float* scales, const int32_t* zero_points,
        int batch_size, int in_channels, int out_channels,
        int input_height, int input_width, int kernel_size
    );
};

class MemoryPool {
public:
    MemoryPool(size_t pool_size);
    ~MemoryPool();

    void* allocate(size_t size, size_t alignment = 32);
    void deallocate(void* ptr);
    void reset();

    size_t get_total_size() const;
    size_t get_used_size() const;
    size_t get_available_size() const;

private:
    char* pool_memory;
    size_t pool_size;
    size_t current_offset;
};

#endif // PERFORMANCE_OPS_H
