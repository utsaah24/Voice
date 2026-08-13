# Voice Pipeline Microservice - Isolation Model

## Overview
This microservice implements **complete resource isolation** for concurrent voice calls. Each call runs as an independent async task with fully isolated resources (pipeline, handlers, sessions), ensuring no interference between calls.

## Architecture

### Async Task Isolation Model

```
┌─────────────────────────────────────────────────────────────┐
│              FastAPI Main Event Loop (asyncio)               │
│                                                              │
│  ┌────────────────┐              ┌────────────────┐        │
│  │  Async Task 1  │              │  Async Task 2  │        │
│  │   (Call A)     │              │   (Call B)     │        │
│  │                │              │                │        │
│  │ ✓ Pipeline     │              │ ✓ Pipeline     │        │
│  │ ✓ LLM Handler  │              │ ✓ LLM Handler  │        │
│  │ ✓ STT/TTS      │              │ ✓ STT/TTS      │        │
│  │ ✓ History      │              │ ✓ History      │        │
│  │ ✓ aiohttp      │              │ ✓ aiohttp      │        │
│  └────────────────┘              └────────────────┘        │
│         ↓                                ↓                  │
│    [Isolated]                       [Isolated]             │
└─────────────────────────────────────────────────────────────┘
```

## Key Components

### 1. CallManager (Async-Safe Coordination)
- **Location**: `call_session_management.py`
- **Purpose**: Track active calls across all async tasks
- **Concurrency Safety**: Uses `asyncio.Lock()` for async-safe operations
- **Features**:
  - Tracks calls per tenant
  - Monitors concurrent call limits
  - Records task IDs for each call
  - Provides system-wide statistics

### 2. Async Semaphore
- **Location**: `agent_creation.py`
- **Purpose**: Limit concurrent calls to prevent resource exhaustion
- **Configuration**: 
  - `MAX_CONCURRENT_TASKS = 100` (adjustable)
- **Behavior**: Queues additional requests when limit is reached

### 3. WebSocket Handler
- **Location**: `agent_creation.py` - `websocket_endpoint()`
- **Flow**:
  1. Accept WebSocket connection
  2. Acquire semaphore slot
  3. Create isolated pipeline and resources
  4. Run call as async task
  5. Clean up resources on completion
  6. Release semaphore slot

### 4. Bot Pipeline (Per-Task Isolation)
- **Location**: `pipecat_service_simple.py`
- **Isolated Resources**:
  - ✅ aiohttp session (per call, separate connection pool)
  - ✅ Pipeline instance (per call, no sharing)
  - ✅ Transport (per call, dedicated WebSocket)
  - ✅ STT/TTS services (per call, separate API connections)
  - ✅ Groq client (per call, isolated instance)

### 5. LLM Handler (Per-Task Isolation)
- **Location**: `llm_handler_simple.py`
- **Isolated State**:
  - ✅ Conversation history (per call, no cross-contamination)
  - ✅ Transcription buffer (per call, independent)
  - ✅ Processing lock (per call, asyncio.Lock per instance)
  - ✅ Streaming state (per call, separate flags)

## Isolation Guarantees

### ✅ Complete Resource Isolation
- Each call has isolated pipeline, handlers, and sessions
- No shared mutable state between calls
- Independent conversation histories per call
- Separate API client connections per call
- Isolated audio processing pipelines per call

### ✅ Async Safety
- CallManager uses `asyncio.Lock()` for coordination
- No race conditions on shared state
- Safe concurrent call registration/unregistration
- Each call's resources are independently managed

### ✅ Resource Management
- Automatic cleanup on call completion
- Task cancellation with proper cleanup
- Connection pooling per call (aiohttp sessions)
- No resource leaks between calls

## Benefits

1. **True Independence**: One call cannot interfere with another's resources
2. **Fault Isolation**: Exception in one call doesn't affect others
3. **Scalability**: Can handle up to `MAX_CONCURRENT_TASKS` concurrent calls
4. **Performance**: Efficient async I/O for voice streaming and API calls
5. **Debugging**: Easy to track calls by task ID

## Monitoring

### System Stats Endpoint
```bash
GET /api/v1/agent/system-stats
```

Response:
```json
{
  "total_active_calls": 5,
  "calls_per_tenant": {
    "123": 2,
    "456": 3
  },
  "unique_tasks": 5,
  "max_concurrent_tasks": 100,
  "isolation_mode": "async_task_isolation",
  "description": "Each call runs as an isolated async task with dedicated resources"
}
```

### Per-Tenant Stats
```bash
GET /api/v1/agent/call-stats/{tenant_id}
```

### Logs
All logs include task IDs for tracking:
```
🔒 Call handler started - task_id: 140234567890123, tenant: 123
🚀 Starting simplified voice bot - call_id: ABC, session: XYZ, task: 140234567890123
🔒 Created isolated aiohttp session for call ABC, task: 140234567890123
💬 User (task 140234567890123): Hello
🤖 Assistant (task 140234567890123): Hi there!
```

## Configuration

### Max Concurrent Tasks
Adjust based on your server capacity:
```python
# In agent_creation.py
MAX_CONCURRENT_TASKS = 100  # Default
```

**Recommendations**:
- Light traffic: 50 concurrent calls
- Medium traffic: 100 concurrent calls
- Heavy traffic: 200+ concurrent calls
- Monitor CPU/memory usage and adjust accordingly

### Call Limits
```python
# Per tenant concurrent calls
MAX_CONCURRENT_CALLS = 3000

# Max call duration
MAX_CALL_DURATION_MINUTES = 30
```

## Performance Characteristics

### Memory Usage
- Each call: ~50-100MB (including pipeline, buffers, connections)
- 100 concurrent calls: ~5-10GB total

### CPU Usage
- Each call: 1-2% idle, up to 30% during LLM streaming
- 100 concurrent calls: Efficiently distributed via async I/O
- Async model is more efficient for I/O-bound operations

### Task Lifecycle
1. **Creation**: ~1-2ms per async task (very fast)
2. **Active**: Lifetime of call (typically 1-30 minutes)
3. **Cleanup**: ~10-20ms per task
4. **Overhead**: Minimal - async tasks are lightweight

## Troubleshooting

### Issue: Calls queuing despite available capacity
**Solution**: Increase `MAX_CONCURRENT_TASKS`

### Issue: High memory usage
**Solution**: 
- Reduce `MAX_CONCURRENT_TASKS`
- Lower `MAX_CONCURRENT_CALLS` per tenant
- Check for resource leaks in long-running calls

### Issue: Semaphore limit reached
**Solution**: 
- Monitor `/system-stats` endpoint
- Scale horizontally (add more service instances)
- Implement call queuing at load balancer level

## Testing Thread Isolation

Run multiple concurrent calls and verify:
```bash
# Terminal 1: Start call 1
curl -X POST http://localhost:8000/api/v1/agent/call/session1/tenant1

# Terminal 2: Start call 2
curl -X POST http://localhost:8000/api/v1/agent/call/session2/tenant2

# Terminal 3: Check isolation
curl http://localhost:8000/api/v1/agent/system-stats
```

Verify:
- ✅ Different task IDs in logs
- ✅ Independent conversation histories
- ✅ No cross-talk between calls
- ✅ Isolated error handling
- ✅ Voice pipeline initializes properly

## Why Async Task Isolation Instead of Threading?

### The Threading Problem
Initially, we attempted to run each call in its own thread with its own event loop. However, this caused **WebSocket connection failures** because:

1. **WebSocket objects are bound to the event loop** they were created in
2. FastAPI's WebSocket uses asyncio primitives tied to one loop
3. Passing WebSockets across threads breaks the connection

### The Async Solution
Instead, we use **async task isolation**:
- ✅ All calls share the main event loop (as designed for asyncio)
- ✅ Each call has completely isolated resources (pipeline, handlers, sessions)
- ✅ WebSocket connections work properly
- ✅ More efficient for I/O-bound operations (which voice calls are)
- ✅ Lighter weight than threads

### Future Enhancements

### Potential Improvements
1. **Dynamic semaphore sizing**: Auto-adjust based on load
2. **Priority queuing**: VIP calls get priority
3. **Graceful degradation**: Queue calls when limit reached
4. **Resource pooling**: Reuse expensive resources across calls
5. **Call migration**: Move long-running calls to dedicated workers

---

**Version**: 1.0  
**Last Updated**: December 2025  
**Status**: Production Ready ✅

