#!/usr/bin/env python3
"""
Example: How to analyze latency metrics after running parallel calls

This script demonstrates how to use the latency tracking system to
analyze bottlenecks in your voice pipeline.
"""

import asyncio
from latency_tracker import get_tracker


async def analyze_metrics():
    """Analyze collected latency metrics"""
    tracker = get_tracker()
    
    print("\n" + "="*60)
    print("LATENCY ANALYSIS REPORT")
    print("="*60 + "\n")
    
    # Get all stats
    all_stats = await tracker.get_all_stats()
    
    if not all_stats:
        print("⚠️  No metrics collected yet. Run some calls first!")
        return
    
    # Define critical operations to analyze
    critical_ops = [
        ("SEMAPHORE_WAIT", "Concurrency Pressure", 50),
        ("PIPELINE_INIT", "Pipeline Setup", 500),
        ("LLM_FIRST_CHUNK", "LLM First Token", 500),
        ("LLM_STREAMING", "LLM Streaming", 2000),
        ("STT_SERVICE", "STT Initialization", 200),
        ("TTS_SERVICE", "TTS Initialization", 200),
        ("AIOHTTP_SESSION", "HTTP Session Creation", 50),
    ]
    
    print("📊 CRITICAL OPERATIONS ANALYSIS\n")
    
    for op_name, description, threshold_ms in critical_ops:
        if op_name in all_stats:
            stats = all_stats[op_name]
            
            # Determine status
            status = "✅"
            if stats['p95'] > threshold_ms * 2:
                status = "🔴 CRITICAL"
            elif stats['p95'] > threshold_ms:
                status = "⚠️  WARNING"
            
            print(f"{status} {description} ({op_name})")
            print(f"   Count: {stats['count']}")
            print(f"   Mean:   {stats['mean']:.2f}ms")
            print(f"   P95:    {stats['p95']:.2f}ms (threshold: {threshold_ms}ms)")
            print(f"   P99:    {stats['p99']:.2f}ms")
            print(f"   Max:    {stats['max']:.2f}ms\n")
    
    print("\n" + "-"*60 + "\n")
    
    # Bottleneck detection
    print("🔍 BOTTLENECK DETECTION\n")
    
    bottlenecks = []
    
    # Check semaphore wait times
    if "SEMAPHORE_WAIT" in all_stats:
        if all_stats["SEMAPHORE_WAIT"]["p95"] > 100:
            bottlenecks.append((
                "High Semaphore Wait Times",
                f"P95: {all_stats['SEMAPHORE_WAIT']['p95']:.2f}ms",
                "Increase MAX_CONCURRENT_TASKS or reduce parallel load"
            ))
    
    # Check LLM latency
    if "LLM_FIRST_CHUNK" in all_stats:
        if all_stats["LLM_FIRST_CHUNK"]["p95"] > 1000:
            bottlenecks.append((
                "High LLM First Token Latency",
                f"P95: {all_stats['LLM_FIRST_CHUNK']['p95']:.2f}ms",
                "Groq API rate limiting or latency - consider request queuing"
            ))
    
    # Check lock contention
    if "LOCK_WAIT" in all_stats:
        if all_stats["LOCK_WAIT"]["p95"] > 50:
            bottlenecks.append((
                "Lock Contention Detected",
                f"P95: {all_stats['LOCK_WAIT']['p95']:.2f}ms",
                "LLM handler lock contention - check for shared state issues"
            ))
    
    # Check service initialization
    for service in ["STT_SERVICE", "TTS_SERVICE"]:
        if service in all_stats:
            if all_stats[service]["p95"] > 400:
                bottlenecks.append((
                    f"Slow {service} Initialization",
                    f"P95: {all_stats[service]['p95']:.2f}ms",
                    "External API latency - check network/API health"
                ))
    
    if bottlenecks:
        for i, (issue, metric, recommendation) in enumerate(bottlenecks, 1):
            print(f"{i}. ⚠️  {issue}")
            print(f"   Metric: {metric}")
            print(f"   Fix: {recommendation}\n")
    else:
        print("✅ No critical bottlenecks detected!\n")
    
    print("="*60 + "\n")
    
    # Export detailed stats
    print("💾 To export detailed metrics:")
    print("   import json")
    print("   with open('latency_stats.json', 'w') as f:")
    print("       json.dump(all_stats, f, indent=2)")
    print()


async def clear_metrics():
    """Clear all collected metrics"""
    tracker = get_tracker()
    await tracker.clear()
    print("✅ Metrics cleared")


if __name__ == "__main__":
    print("\n🔬 Latency Tracker Analysis Tool\n")
    print("Usage:")
    print("  1. Run your application with parallel calls")
    print("  2. Run this script to analyze metrics")
    print("  3. Check the report for bottlenecks\n")
    
    asyncio.run(analyze_metrics())
