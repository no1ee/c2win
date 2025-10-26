"""
GPU Performance Benchmark
Compare CPU vs GPU performance for statistical analysis
"""

import sys
sys.path.insert(0, '/home/user/c2win')

from src.analysis.enhanced_rolling_tracer import EnhancedRollingTracer
from src.analysis.gpu_enhanced_tracer import GPUEnhancedTracer
from src.environment.data_loader import DataLoader
import time
import numpy as np


def benchmark_cpu_vs_gpu():
    """Benchmark CPU vs GPU performance."""
    print("="*80)
    print("CPU vs GPU PERFORMANCE BENCHMARK")
    print("="*80)

    # Load data
    print("\nLoading data...")
    data_loader = DataLoader(interval='5m')
    try:
        data_loader.load_from_cache()
    except:
        data_loader.download_and_cache(source='yahoo')

    df = data_loader.df.tail(2000)  # Use recent 2000 candles
    print(f"✅ Loaded {len(df)} candles")

    # Split for training
    train_df = df.iloc[:1600].copy()

    results = {}

    # ========================================
    # TEST 1: Standard CPU Version
    # ========================================
    print("\n" + "="*80)
    print("TEST 1: Standard CPU Version (Original)")
    print("="*80)

    start_time = time.time()

    cpu_tracer = EnhancedRollingTracer(
        window_size=288,
        step_size=12
    )

    cpu_summary = cpu_tracer.run_enhanced_analysis(train_df)

    cpu_time = time.time() - start_time

    results['cpu_standard'] = {
        'time': cpu_time,
        'trades': len(cpu_tracer.rolling_trades),
        'models': len(cpu_tracer.models)
    }

    print(f"\n⏱️  CPU Time: {cpu_time:.2f} seconds")
    print(f"   Trades found: {len(cpu_tracer.rolling_trades)}")
    print(f"   Models trained: {len(cpu_tracer.models)}")

    # ========================================
    # TEST 2: GPU Version (Standard Mode)
    # ========================================
    print("\n" + "="*80)
    print("TEST 2: GPU Version (Standard Mode)")
    print("="*80)

    start_time = time.time()

    gpu_tracer_std = GPUEnhancedTracer(
        window_size=288,
        step_size=12,
        use_gpu=True,
        use_deep_learning=False,
        heavy_mode=False
    )

    gpu_std_summary = gpu_tracer_std.run_analysis(train_df)

    gpu_std_time = time.time() - start_time

    results['gpu_standard'] = {
        'time': gpu_std_time,
        'trades': len(gpu_tracer_std.rolling_trades),
        'models': len(gpu_tracer_std.models)
    }

    print(f"\n⏱️  GPU Time: {gpu_std_time:.2f} seconds")
    print(f"   Trades found: {len(gpu_tracer_std.rolling_trades)}")
    print(f"   Models trained: {len(gpu_tracer_std.models)}")
    print(f"   Speedup: {cpu_time / gpu_std_time:.2f}x")

    # ========================================
    # TEST 3: GPU Version (Heavy Mode)
    # ========================================
    print("\n" + "="*80)
    print("TEST 3: GPU Version (HEAVY Mode)")
    print("="*80)

    start_time = time.time()

    gpu_tracer_heavy = GPUEnhancedTracer(
        window_size=288,
        step_size=12,
        use_gpu=True,
        use_deep_learning=False,
        heavy_mode=True  # More models, more features
    )

    gpu_heavy_summary = gpu_tracer_heavy.run_analysis(train_df)

    gpu_heavy_time = time.time() - start_time

    results['gpu_heavy'] = {
        'time': gpu_heavy_time,
        'trades': len(gpu_tracer_heavy.rolling_trades),
        'models': len(gpu_tracer_heavy.models)
    }

    print(f"\n⏱️  GPU Heavy Time: {gpu_heavy_time:.2f} seconds")
    print(f"   Trades found: {len(gpu_tracer_heavy.rolling_trades)}")
    print(f"   Models trained: {len(gpu_tracer_heavy.models)}")
    print(f"   Speedup vs CPU: {cpu_time / gpu_heavy_time:.2f}x")

    # ========================================
    # TEST 4: GPU + Deep Learning (if available)
    # ========================================
    print("\n" + "="*80)
    print("TEST 4: GPU + Deep Learning (MAXIMUM)")
    print("="*80)

    try:
        import tensorflow as tf

        start_time = time.time()

        gpu_tracer_dl = GPUEnhancedTracer(
            window_size=288,
            step_size=12,
            use_gpu=True,
            use_deep_learning=True,  # Add TensorFlow models
            heavy_mode=True
        )

        gpu_dl_summary = gpu_tracer_dl.run_analysis(train_df)

        gpu_dl_time = time.time() - start_time

        results['gpu_deep_learning'] = {
            'time': gpu_dl_time,
            'trades': len(gpu_tracer_dl.rolling_trades),
            'models': len(gpu_tracer_dl.models)
        }

        print(f"\n⏱️  GPU + DL Time: {gpu_dl_time:.2f} seconds")
        print(f"   Trades found: {len(gpu_tracer_dl.rolling_trades)}")
        print(f"   Models trained: {len(gpu_tracer_dl.models)}")
        print(f"   Speedup vs CPU: {cpu_time / gpu_dl_time:.2f}x")

    except ImportError:
        print("\n⚠️  TensorFlow not available, skipping deep learning test")
        results['gpu_deep_learning'] = None

    # ========================================
    # SUMMARY
    # ========================================
    print("\n" + "="*80)
    print("PERFORMANCE SUMMARY")
    print("="*80)

    print(f"\n{'Method':<25} {'Time (s)':<12} {'Speedup':<12} {'Models':<10} {'Trades':<10}")
    print("-"*80)

    baseline_time = results['cpu_standard']['time']

    for method, data in results.items():
        if data is None:
            continue

        speedup = baseline_time / data['time']

        print(f"{method:<25} {data['time']:>10.2f}s  {speedup:>10.2f}x  {data['models']:>8}  {data['trades']:>8}")

    # Model comparison
    print("\n" + "="*80)
    print("MODEL DETAILS")
    print("="*80)

    print(f"\nCPU Standard Models:")
    for model in cpu_tracer.models.keys():
        print(f"  - {model}")

    print(f"\nGPU Heavy Models:")
    for model in gpu_tracer_heavy.models.keys():
        print(f"  - {model}")

    # Recommendations
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)

    if 'gpu_standard' in results and results['gpu_standard']['time'] < baseline_time:
        speedup = baseline_time / results['gpu_standard']['time']
        print(f"\n✅ GPU provides {speedup:.2f}x speedup!")
        print(f"   Recommended for: Production trading")

    if 'gpu_heavy' in results:
        heavy_speedup = baseline_time / results['gpu_heavy']['time']
        print(f"\n🚀 GPU Heavy Mode: {len(gpu_tracer_heavy.models)} models")
        print(f"   Performance: {heavy_speedup:.2f}x faster than CPU")
        print(f"   Recommended for: Maximum accuracy")

    if results.get('gpu_deep_learning'):
        dl_speedup = baseline_time / results['gpu_deep_learning']['time']
        print(f"\n🔥 GPU + Deep Learning: {len(gpu_tracer_dl.models)} models")
        print(f"   Performance: {dl_speedup:.2f}x faster than CPU")
        print(f"   Recommended for: Research and maximum performance")

    print("\n" + "="*80)
    print("For Colab L4 GPU: Use 'heavy_mode=True' for best results!")
    print("="*80)


if __name__ == "__main__":
    benchmark_cpu_vs_gpu()
