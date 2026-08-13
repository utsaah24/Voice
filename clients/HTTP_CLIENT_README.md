# Main App HTTP Client - Installation & Usage

## ✅ What Was Created

### 1. HTTP Client Module
- **File**: `clients/main_app_client.py` (11.7 KB)
- **Features**:
  - 7 API methods for Main App communication
  - Automatic retry logic (3 attempts with exponential backoff)
  - Comprehensive error handling and logging
  - Async/await support

### 2. Configuration Management
- **File**: `config.py`
- **Features**:
  - Pydantic settings for type-safe configuration
  - Environment variable loading
  - Default values for all settings

### 3. Supporting Files
- **Files Created**:
  - `clients/__init__.py` - Package initialization
  - `core/__init__.py` - Core utilities package
  - `.env.example` - Configuration template
  - `test_main_app_client.py` - Test script

### 4. Dependencies
- **Updated**: `requirements.txt`
- **Added**: `tenacity==8.2.3` for retry logic

---

## 📦 Installation Steps

### Step 1: Install Dependencies
```bash
cd /root/voice-pipeline-microservice
pip install -r requirements.txt
```

### Step 2: Configure Environment
```bash
# Copy example to create your .env file
cp .env.example .env

# Edit .env and set these REQUIRED variables:
# MAIN_APP_URL=http://your-main-app-url:8000
# MAIN_APP_API_KEY=your-secret-api-key  (if authentication enabled)
```

**Critical Settings in .env**:
```bash
# Main App Connection (REQUIRED)
MAIN_APP_URL=http://localhost:8000
MAIN_APP_API_KEY=your-api-key-here
```

### Step 3: Test the Client
```bash
# Run the test script
python test_main_app_client.py
```

**Note**: This will fail if Main App is not running! That's expected.

---

## 🔌 API Methods Available

### 1. `get_agent_config(session_id, tenant_id)`
Fetches agent configuration (system prompt, LLM model, TTS settings, tools, etc.)

### 2. `check_quota(tenant_id)`
Checks if tenant can make calls (quota verification)

### 3. `query_rag(query, collection_id, top_k=3)`
Queries the knowledge base / RAG system

### 4. `execute_tool(tool_name, tenant_id, **kwargs)`
Delegates tool execution to Main App (email, bookings, CRM, etc.)

### 5. `save_conversation_batch(session_id, messages)`
Batch saves conversation messages

### 6. `get_caller_context(phone_number)`
Gets context for returning callers (conversation history, facts)

### 7. `notify_call_complete(session_id, call_sid, duration_seconds)`
Notifies Main App that call has ended (triggers summarization)

---

## 💻 Usage Example

```python
from clients.main_app_client import MainAppClient

# Initialize client (reads from .env automatically)
client = MainAppClient()

# Example: Fetch agent configuration
async def get_config():
    try:
        config = await client.get_agent_config(
            session_id="agent-123",
            tenant_id="tenant-456"
        )
        print(f"System prompt: {config['system_prompt']}")
        print(f"LLM model: {config['llm_model']}")
        print(f"Language: {config['language']}")
        return config
    finally:
        await client.close()

# Run it
import asyncio
asyncio.run(get_config())
```

---

## 🚦 Next Steps

### Immediate (Required for Service to Work):
1. **Update .env** with your Main App URL
2. **Install dependencies**: `pip install -r requirements.txt`
3. **Verify Main App is running** and accessible

### Phase 2 (Next Implementation):
1. **Conversation Buffer** - Buffer messages and auto-flush to Main App
2. **Integration in pipecat_service_simple.py** - Use client in call handling
3. **Dynamic config loading** - Replace hardcoded values with API calls

### Testing Checklist:
- [ ] Main App is running and accessible
- [ ] .env configured with correct MAIN_APP_URL
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Test script runs without connection errors
- [ ] All 7 API endpoints respond (requires Main App implementation)

---

## ⚠️ Important Notes

1. **Main App Must Implement These APIs**
   - The Voice Service now expects these 7 endpoints
   - Main App needs to implement `/api/voice/*` routes
   - See implementation_plan.md for Main App API specifications

2. **Authentication**
   - Set `MAIN_APP_API_KEY` if Main App requires authentication
   - Client sends API key in `X-API-Key` header
   - Optional for development, recommended for production

3. **Retry Logic**
   - Client automatically retries failed requests (3 attempts)
   - Exponential backoff (1s, 2s, 4s...)
   - Only retries on network/timeout errors, not HTTP errors

4. **Error Handling**
   - All methods raise exceptions on failure
   - Errors are logged automatically
   - Wrap calls in try/except in your code

---

## 🐛 Troubleshooting

### "Connection refused" error
- Main App is not running
- Check MAIN_APP_URL in .env
- Verify Main App is listening on correct port

### "404 Not Found" error
- Main App doesn't have the /api/voice/* endpoints yet
- Implement the Main App APIs first

### "401 Unauthorized" error
- API key mismatch
- Check MAIN_APP_API_KEY in .env
- Verify Main App authentication configuration

---

## 📁 Files Created

```
voice-pipeline-microservice/
├── clients/
│   ├── __init__.py
│   └── main_app_client.py  ← HTTP client (11.7 KB)
├── core/
│   └── __init__.py
├── config.py                ← Configuration management
├── .env.example             ← Configuration template
├── test_main_app_client.py  ← Test script
└── requirements.txt         ← Updated with tenacity
```

---

**Status**: ✅ HTTP Client Implementation Complete
**Next**: Conversation Buffering (Phase 2)
