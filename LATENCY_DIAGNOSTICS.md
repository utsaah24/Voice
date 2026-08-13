# Latency Diagnostics Quick Reference

## Quick Start

After running your parallel calls, check the logs for these key markers:

### 🔴 Critical Issues (Fix Immediately)

```bash
# High semaphore wait times (>100ms)
grep "SEMAPHORE_WAIT" logs.txt | grep -E "[0-9]{3,}\."

# High LLM first token latency (>1000ms)  
grep "LLM_FIRST_CHUNK" logs.txt | awk '{if ($NF > 1000) print}'

# Lock contention (>50ms)
grep "LOCK_WAIT" logs.txt | grep -v SEMAPHORE
```

### ⚠️ Performance Issues (Investigate)

```bash
# Slow service initialization (>400ms)
grep -E "(STT_SERVICE|TTS_SERVICE)" logs.txt

# Slow chunk streaming
grep "CHUNK_INTERVAL.*SLOW" logs.txt

# High pipeline init times (>800ms)
grep "PIPELINE_INIT" logs.txt
```

## Automated Analysis

```bash
python analyze_latency.py
```

This will show:
- Statistical summary of all operations
- Bottleneck detection
- Specific recommendations

## Common Problems & Solutions

| Symptom | Cause | Fix |
|---------|-------|-----|
| High SEMAPHORE_WAIT | Too many parallel calls | Increase MAX_CONCURRENT_TASKS |
| High LLM_FIRST_CHUNK | Groq API rate limit | Implement request queuing |
| High LOCK_WAIT | Lock contention | Check for shared state bugs |
| High STT/TTS_SERVICE | External API latency | Check network/API status |
| Increasing latency over time | Resource exhaustion | Monitor system resources |

## Log Export

```bash
# Export logs with timestamps for analysis
python app.py 2>&1 | tee -a latency_$(date +%Y%m%d_%H%M%S).log
```

## Key Metrics to Watch

- **SEMAPHORE_WAIT**: Should be <50ms
- **LLM_FIRST_CHUNK**: Should be <500ms  
- **PIPELINE_INIT**: Should be <500ms
- **STT/TTS_SERVICE**: Should be <200ms
- **LOCK_WAIT**: Should be <10ms
