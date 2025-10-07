
// Python bindings using pybind11
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "performance_ops.h"

namespace py = pybind11;

PYBIND11_MODULE(performance_ops, m) {
    m.doc() = "Performance-optimized C++ operations for neural network inference";

    py::class_<PerformanceOptimizedInference>(m, "PerformanceOptimizedInference")
        .def(py::init<const std::string&>())
        .def("initialize", &PerformanceOptimizedInference::initialize)
        .def("inference", &PerformanceOptimizedInference::inference)
        .def("batch_inference", &PerformanceOptimizedInference::batch_inference)
        .def("get_performance_metrics", &PerformanceOptimizedInference::get_performance_metrics);

    py::class_<PerformanceOptimizedInference::PerformanceMetrics>(m, "PerformanceMetrics")
        .def_readwrite("execution_time_ms", &PerformanceOptimizedInference::PerformanceMetrics::execution_time_ms)
        .def_readwrite("memory_usage_bytes", &PerformanceOptimizedInference::PerformanceMetrics::memory_usage_bytes)
        .def_readwrite("peak_memory_bytes", &PerformanceOptimizedInference::PerformanceMetrics::peak_memory_bytes);

    py::class_<MemoryPool>(m, "MemoryPool")
        .def(py::init<size_t>())
        .def("get_total_size", &MemoryPool::get_total_size)
        .def("get_used_size", &MemoryPool::get_used_size)
        .def("get_available_size", &MemoryPool::get_available_size)
        .def("reset", &MemoryPool::reset);
}
