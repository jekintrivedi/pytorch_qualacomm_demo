
"""
Performance Profiler for ML model deployment analysis.
Provides comprehensive profiling of latency, throughput, memory usage, and power consumption.
"""

import time
import numpy as np
import logging
import threading
import psutil
import os
from typing import Dict, List, Tuple, Optional, Any, Callable
from collections import defaultdict, deque
from dataclasses import dataclass
import json

@dataclass
class ProfileResult:
    """Container for profiling results."""
    operation_name: str
    execution_time_ms: float
    memory_usage_mb: float
    cpu_usage_percent: float
    peak_memory_mb: float

class PerformanceProfiler:
    """
    Comprehensive performance profiler for ML model deployment.
    Tracks latency, throughput, memory, and power consumption.
    """

    def __init__(self, enable_detailed_profiling: bool = True):
        """
        Initialize performance profiler.

        Args:
            enable_detailed_profiling: Enable detailed per-operation profiling
        """
        self.enable_detailed_profiling = enable_detailed_profiling

        # Profiling data storage
        self.operation_times = defaultdict(list)
        self.memory_snapshots = []
        self.cpu_usage_history = deque(maxlen=1000)
        self.throughput_history = deque(maxlen=100)

        # System monitoring
        self.process = psutil.Process()
        self.system_start_time = time.time()

        # Thread safety
        self._lock = threading.RLock()

        # Active profiling sessions
        self._active_sessions = {}

    def start_profiling_session(self, session_name: str) -> str:
        """
        Start a new profiling session.

        Args:
            session_name: Name of the profiling session

        Returns:
            Session ID
        """
        session_id = f"{session_name}_{int(time.time() * 1000)}"

        with self._lock:
            self._active_sessions[session_id] = {
                'name': session_name,
                'start_time': time.perf_counter(),
                'start_memory': self._get_memory_usage(),
                'operations': [],
                'system_metrics': {
                    'cpu_start': self.process.cpu_percent(),
                    'memory_start': self.process.memory_info().rss / 1024 / 1024
                }
            }

        logging.info(f"Started profiling session: {session_id}")
        return session_id

    def end_profiling_session(self, session_id: str) -> Dict[str, Any]:
        """
        End profiling session and return results.

        Args:
            session_id: Session ID to end

        Returns:
            Comprehensive profiling results
        """
        with self._lock:
            if session_id not in self._active_sessions:
                raise ValueError(f"Session {session_id} not found")

            session = self._active_sessions.pop(session_id)
            end_time = time.perf_counter()
            end_memory = self._get_memory_usage()

            # Calculate session metrics
            total_time = end_time - session['start_time']
            memory_delta = end_memory - session['start_memory']

            results = {
                'session_name': session['name'],
                'session_id': session_id,
                'total_time_ms': total_time * 1000,
                'memory_delta_mb': memory_delta,
                'operations': session['operations'],
                'operation_summary': self._summarize_operations(session['operations']),
                'system_metrics': {
                    'cpu_avg': np.mean(list(self.cpu_usage_history)) if self.cpu_usage_history else 0,
                    'memory_peak_mb': max(self.memory_snapshots) if self.memory_snapshots else 0,
                    'memory_final_mb': end_memory
                }
            }

        logging.info(f"Ended profiling session: {session_id}")
        return results

    def profile_operation(self, operation_name: str, 
                         operation_func: Callable, 
                         *args, **kwargs) -> Tuple[Any, ProfileResult]:
        """
        Profile a single operation.

        Args:
            operation_name: Name of the operation
            operation_func: Function to profile
            *args, **kwargs: Arguments for the operation

        Returns:
            Tuple of (operation_result, profile_result)
        """
        # Pre-operation measurements
        start_time = time.perf_counter()
        start_memory = self._get_memory_usage()
        start_cpu = self.process.cpu_percent()

        # Execute operation
        try:
            result = operation_func(*args, **kwargs)
        except Exception as e:
            logging.error(f"Operation {operation_name} failed: {e}")
            raise

        # Post-operation measurements
        end_time = time.perf_counter()
        end_memory = self._get_memory_usage()
        end_cpu = self.process.cpu_percent()

        # Calculate metrics
        execution_time_ms = (end_time - start_time) * 1000
        memory_usage_mb = end_memory - start_memory
        cpu_usage_percent = (start_cpu + end_cpu) / 2

        # Track peak memory during operation
        peak_memory_mb = max(start_memory, end_memory)

        profile_result = ProfileResult(
            operation_name=operation_name,
            execution_time_ms=execution_time_ms,
            memory_usage_mb=memory_usage_mb,
            cpu_usage_percent=cpu_usage_percent,
            peak_memory_mb=peak_memory_mb
        )

        # Store results
        with self._lock:
            self.operation_times[operation_name].append(execution_time_ms)
            self.memory_snapshots.append(end_memory)
            self.cpu_usage_history.append(cpu_usage_percent)

            # Add to active sessions
            for session in self._active_sessions.values():
                session['operations'].append({
                    'name': operation_name,
                    'execution_time_ms': execution_time_ms,
                    'memory_usage_mb': memory_usage_mb,
                    'timestamp': time.time()
                })

        return result, profile_result

    def benchmark_inference(self, inference_func: Callable, 
                          input_data: Any, 
                          num_iterations: int = 100,
                          warmup_iterations: int = 10) -> Dict[str, Any]:
        """
        Benchmark inference performance with multiple iterations.

        Args:
            inference_func: Inference function to benchmark
            input_data: Input data for inference
            num_iterations: Number of benchmark iterations
            warmup_iterations: Number of warmup iterations

        Returns:
            Comprehensive benchmark results
        """
        session_id = self.start_profiling_session(f"benchmark_{num_iterations}_iterations")

        try:
            # Warmup phase
            logging.info(f"Running {warmup_iterations} warmup iterations...")
            for i in range(warmup_iterations):
                inference_func(input_data)

            # Benchmark phase
            logging.info(f"Running {num_iterations} benchmark iterations...")
            latencies = []
            throughput_samples = []

            for i in range(num_iterations):
                batch_start = time.perf_counter()

                # Profile single inference
                _, profile_result = self.profile_operation(
                    f"inference_iter_{i}", 
                    inference_func, 
                    input_data
                )

                batch_end = time.perf_counter()

                latencies.append(profile_result.execution_time_ms)
                throughput_samples.append(1.0 / (batch_end - batch_start))

                # Collect system metrics periodically
                if i % 10 == 0:
                    self._collect_system_metrics()

            # Calculate statistics
            benchmark_results = {
                'num_iterations': num_iterations,
                'latency_statistics': {
                    'mean_ms': np.mean(latencies),
                    'median_ms': np.median(latencies),
                    'std_ms': np.std(latencies),
                    'min_ms': np.min(latencies),
                    'max_ms': np.max(latencies),
                    'p95_ms': np.percentile(latencies, 95),
                    'p99_ms': np.percentile(latencies, 99)
                },
                'throughput_statistics': {
                    'mean_fps': np.mean(throughput_samples),
                    'median_fps': np.median(throughput_samples),
                    'std_fps': np.std(throughput_samples),
                    'min_fps': np.min(throughput_samples),
                    'max_fps': np.max(throughput_samples)
                },
                'memory_statistics': self._get_memory_statistics(),
                'cpu_statistics': self._get_cpu_statistics()
            }

        finally:
            session_results = self.end_profiling_session(session_id)
            benchmark_results['session_results'] = session_results

        return benchmark_results

    def profile_model_loading(self, model_loader: Callable) -> Dict[str, Any]:
        """
        Profile model loading performance.

        Args:
            model_loader: Function that loads the model

        Returns:
            Model loading profiling results
        """
        session_id = self.start_profiling_session("model_loading")

        try:
            model, profile_result = self.profile_operation("load_model", model_loader)

            loading_results = {
                'loading_time_ms': profile_result.execution_time_ms,
                'memory_usage_mb': profile_result.memory_usage_mb,
                'peak_memory_mb': profile_result.peak_memory_mb,
                'model_loaded': model is not None
            }

        finally:
            session_results = self.end_profiling_session(session_id)
            loading_results['session_results'] = session_results

        return loading_results

    def profile_batch_processing(self, batch_processor: Callable,
                               batch_sizes: List[int],
                               sample_data: Any) -> Dict[str, Any]:
        """
        Profile batch processing performance across different batch sizes.

        Args:
            batch_processor: Function that processes batches
            batch_sizes: List of batch sizes to test
            sample_data: Sample data for creating batches

        Returns:
            Batch processing profiling results
        """
        session_id = self.start_profiling_session("batch_processing")
        batch_results = {}

        try:
            for batch_size in batch_sizes:
                # Create batch data
                batch_data = [sample_data for _ in range(batch_size)]

                # Profile batch processing
                _, profile_result = self.profile_operation(
                    f"batch_size_{batch_size}",
                    batch_processor,
                    batch_data
                )

                # Calculate per-sample metrics
                per_sample_latency = profile_result.execution_time_ms / batch_size
                batch_throughput = batch_size / (profile_result.execution_time_ms / 1000)

                batch_results[batch_size] = {
                    'total_time_ms': profile_result.execution_time_ms,
                    'per_sample_latency_ms': per_sample_latency,
                    'throughput_samples_per_sec': batch_throughput,
                    'memory_usage_mb': profile_result.memory_usage_mb,
                    'efficiency_score': batch_throughput / batch_size  # Higher is better
                }

        finally:
            session_results = self.end_profiling_session(session_id)

        return {
            'batch_results': batch_results,
            'optimal_batch_size': self._find_optimal_batch_size(batch_results),
            'session_results': session_results
        }

    def get_system_overview(self) -> Dict[str, Any]:
        """Get comprehensive system performance overview."""
        with self._lock:
            return {
                'system_info': {
                    'cpu_count': psutil.cpu_count(),
                    'memory_total_gb': psutil.virtual_memory().total / (1024**3),
                    'python_process_id': os.getpid()
                },
                'profiling_summary': {
                    'total_operations': sum(len(ops) for ops in self.operation_times.values()),
                    'unique_operations': len(self.operation_times),
                    'active_sessions': len(self._active_sessions),
                    'total_profiling_time_hours': (time.time() - self.system_start_time) / 3600
                },
                'current_metrics': {
                    'memory_usage_mb': self._get_memory_usage(),
                    'cpu_usage_percent': self.process.cpu_percent(),
                    'memory_snapshots_count': len(self.memory_snapshots),
                    'cpu_history_count': len(self.cpu_usage_history)
                }
            }

    def export_results(self, filepath: str, session_ids: Optional[List[str]] = None):
        """
        Export profiling results to JSON file.

        Args:
            filepath: Path to export file
            session_ids: Optional list of session IDs to export
        """
        export_data = {
            'system_overview': self.get_system_overview(),
            'operation_statistics': self._get_operation_statistics(),
            'export_timestamp': time.time()
        }

        if session_ids:
            # Export specific sessions (if they were stored)
            export_data['sessions'] = {
                sid: results for sid, results in self._active_sessions.items() 
                if sid in session_ids
            }

        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)

        logging.info(f"Profiling results exported to {filepath}")

    # Private helper methods
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        return self.process.memory_info().rss / 1024 / 1024

    def _collect_system_metrics(self):
        """Collect current system metrics."""
        with self._lock:
            self.memory_snapshots.append(self._get_memory_usage())
            self.cpu_usage_history.append(self.process.cpu_percent())

    def _summarize_operations(self, operations: List[Dict]) -> Dict[str, Any]:
        """Summarize operations from a session."""
        if not operations:
            return {}

        op_times = defaultdict(list)
        for op in operations:
            op_times[op['name']].append(op['execution_time_ms'])

        summary = {}
        for op_name, times in op_times.items():
            summary[op_name] = {
                'count': len(times),
                'total_time_ms': sum(times),
                'mean_time_ms': np.mean(times),
                'std_time_ms': np.std(times)
            }

        return summary

    def _get_memory_statistics(self) -> Dict[str, float]:
        """Get memory usage statistics."""
        if not self.memory_snapshots:
            return {}

        return {
            'mean_mb': np.mean(self.memory_snapshots),
            'peak_mb': np.max(self.memory_snapshots),
            'std_mb': np.std(self.memory_snapshots)
        }

    def _get_cpu_statistics(self) -> Dict[str, float]:
        """Get CPU usage statistics."""
        if not self.cpu_usage_history:
            return {}

        cpu_data = list(self.cpu_usage_history)
        return {
            'mean_percent': np.mean(cpu_data),
            'max_percent': np.max(cpu_data),
            'std_percent': np.std(cpu_data)
        }

    def _get_operation_statistics(self) -> Dict[str, Dict]:
        """Get statistics for all operations."""
        stats = {}

        for op_name, times in self.operation_times.items():
            if times:
                stats[op_name] = {
                    'count': len(times),
                    'total_time_ms': sum(times),
                    'mean_time_ms': np.mean(times),
                    'median_time_ms': np.median(times),
                    'std_time_ms': np.std(times),
                    'min_time_ms': np.min(times),
                    'max_time_ms': np.max(times)
                }

        return stats

    def _find_optimal_batch_size(self, batch_results: Dict[int, Dict]) -> int:
        """Find optimal batch size based on efficiency score."""
        if not batch_results:
            return 1

        optimal_batch_size = max(
            batch_results.keys(),
            key=lambda bs: batch_results[bs]['efficiency_score']
        )

        return optimal_batch_size

# Context manager for easy profiling
class ProfilerContext:
    """Context manager for automatic profiling sessions."""

    def __init__(self, profiler: PerformanceProfiler, session_name: str):
        self.profiler = profiler
        self.session_name = session_name
        self.session_id = None
        self.results = None

    def __enter__(self):
        self.session_id = self.profiler.start_profiling_session(self.session_name)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.session_id:
            self.results = self.profiler.end_profiling_session(self.session_id)

    def get_results(self) -> Optional[Dict[str, Any]]:
        """Get profiling results after context exits."""
        return self.results

# Example usage
def demonstrate_performance_profiler():
    """Demonstrate performance profiler usage."""
    profiler = PerformanceProfiler()

    # Simple operation profiling
    def dummy_inference(data):
        time.sleep(0.01)  # Simulate 10ms inference
        return np.random.randn(10)

    # Profile single operation
    result, profile_result = profiler.profile_operation(
        "dummy_inference", 
        dummy_inference, 
        np.random.randn(100)
    )

    print(f"Operation profiled: {profile_result.execution_time_ms:.2f}ms")

    # Benchmark inference
    input_data = np.random.randn(1, 3, 224, 224)
    benchmark_results = profiler.benchmark_inference(
        dummy_inference, 
        input_data, 
        num_iterations=50
    )

    print(f"Benchmark results: {benchmark_results['latency_statistics']}")

    # Use context manager
    with ProfilerContext(profiler, "context_demo") as ctx:
        for i in range(5):
            dummy_inference(input_data)

    context_results = ctx.get_results()
    print(f"Context profiling: {len(context_results['operations'])} operations")

    # Export results
    profiler.export_results("profiling_results.json")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    demonstrate_performance_profiler()
