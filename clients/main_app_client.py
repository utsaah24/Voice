"""HTTP Client for Main App communication"""

import httpx
import os
import logging
from enum import Enum
from typing import Dict, List, Optional
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

logger = logging.getLogger(__name__)


class CallTerminationReason(Enum):
    """Reasons a call may be terminated by the platform (vs. user hangup)."""
    CONCURRENT_LIMIT = "concurrent_limit"
    SUBSCRIPTION_INACTIVE = "subscription_inactive"
    BALANCE_EXHAUSTED = "balance_exhausted"
    USER_HANGUP = "user_hangup"
    TIMEOUT = "timeout"
    ERROR = "error"


TERMINATION_GOODBYE_MESSAGES = {
    CallTerminationReason.CONCURRENT_LIMIT: "We are currently experiencing high call volume. Please try again shortly. Goodbye.",
    CallTerminationReason.SUBSCRIPTION_INACTIVE: "Your subscription is currently inactive. Please contact support. Goodbye.",
    CallTerminationReason.BALANCE_EXHAUSTED: "Your account balance has been reached. Please contact support. Goodbye.",
    CallTerminationReason.USER_HANGUP: "Thank you for calling. Goodbye.",
    CallTerminationReason.TIMEOUT: "This call has reached its maximum duration. Goodbye.",
    CallTerminationReason.ERROR: "We are unable to continue this call at this time. Goodbye.",
}


async def send_termination_message(reason: "CallTerminationReason", websocket_or_task):
    """
    Speak the goodbye message matching the termination reason, then close the
    call. `websocket_or_task` may be a PipelineTask (with push_frame) or a
    raw websocket (with send_text/close); handle both.
    """
    from pipecat.frames.frames import TTSSpeakFrame, EndFrame

    message = TERMINATION_GOODBYE_MESSAGES.get(
        reason, TERMINATION_GOODBYE_MESSAGES[CallTerminationReason.ERROR]
    )
    try:
        if hasattr(websocket_or_task, "push_frame"):
            await websocket_or_task.push_frame(TTSSpeakFrame(message))
            await websocket_or_task.push_frame(EndFrame())
        elif hasattr(websocket_or_task, "close"):
            try:
                await websocket_or_task.send_text(message)
            except Exception:
                pass
            await websocket_or_task.close()
    except Exception as e:
        logger.error(f"send_termination_message failed for reason {reason}: {e}")


class MainAppClient:
    """
    HTTP client for communicating with the Main App service.
    Handles agent configs, quota checks, RAG queries, tool execution, and conversation persistence.
    """
    
    def __init__(self, base_url: str = None, api_key: str = None):
        """
        Initialize Main App client.
        
        Args:
            base_url: Main App base URL (defaults to MAIN_APP_URL env var)
            api_key: API key for authentication (defaults to MAIN_APP_API_KEY env var)
        """
        self.base_url = base_url or os.getenv("MAIN_APP_URL", "http://localhost:8000")
        self.api_key = api_key or os.getenv("MAIN_APP_API_KEY", "")
        
        # Configure headers
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        
        # Create async HTTP client with timeout
        self.client = httpx.AsyncClient(
            timeout=30.0,
            headers=headers,
            follow_redirects=True
        )
        
        logger.info(f"MainAppClient initialized with base_url: {self.base_url}")
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        reraise=True
    )
    async def get_agent_config(self, session_id: str, tenant_id: str) -> Dict:
        """
        Fetch agent configuration from Main App.
        
        Args:
            session_id: Agent session ID
            tenant_id: Tenant ID
            
        Returns:
            Dict containing agent configuration:
            {
                "system_prompt": str,
                "llm_model": str,
                "temperature": float,
                "tts_provider": str,
                "tts_voice": str,
                "language": str,
                "enabled_tools": dict,
                "rag_collection_id": str
            }
        """
        url = f"{self.base_url}/api/voice/agent-config/{session_id}/{tenant_id}"
        
        try:
            logger.debug(f"Fetching agent config: {url}")
            response = await self.client.get(url)
            response.raise_for_status()
            config = response.json()
            logger.info(f"Agent config retrieved for session {session_id}")
            return config
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching agent config: {e.response.status_code} - {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Error fetching agent config: {e}")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        reraise=True
    )
    async def check_quota(self, session_id: str, tenant_id: str) -> Dict:
        """
        Check if tenant/session can make calls.
        
        Args:
            session_id: Agent session ID (session-scoped quota routing)
            tenant_id: Tenant ID
            
        Returns:
            Dict containing quota status keyed by call_id/session_id:
            {
                "can_call": bool,
                "remaining_minutes": int,
                "max_concurrent": int,
                "message": str (if can_call is False)
            }
        """
        url = f"{self.base_url}/api/voice/check-quota/{tenant_id}"
        
        try:
            logger.debug(f"Checking quota: {url}")
            response = await self.client.get(url)
            response.raise_for_status()
            quota = response.json()
            logger.info(f"Quota check for tenant {tenant_id}: can_call={quota.get('can_call')}")
            return quota
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error checking quota: {e.response.status_code} - {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Error checking quota: {e}")
            raise
    
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        reraise=True
    )
    async def query_rag(self, query: str, collection_id: str, top_k: int = 3) -> Dict:
        """
        Query RAG/knowledge base.
        
        Args:
            query: Search query
            collection_id: Knowledge base collection ID
            top_k: Number of results to return
            
        Returns:
            Dict containing RAG results:
            {
                "context": str,
                "results": List[Dict],
                "found": bool
            }
        """
        url = f"{self.base_url}/api/voice/rag/query"
        payload = {
            "query": query,
            "collection_id": collection_id,
            "top_k": top_k
        }
        
        try:
            logger.debug(f"RAG query: {query[:50]}...")
            response = await self.client.post(url, json=payload)
            response.raise_for_status()
            results = response.json()
            logger.info(f"RAG query completed, found={results.get('found', False)}")
            return results
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error in RAG query: {e.response.status_code} - {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Error in RAG query: {e}")
            raise
    
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        reraise=True
    )
    async def execute_tool(self, tool_name: str, tenant_id: str, **kwargs) -> Dict:
        """
        Execute a tool via Main App.
        
        Args:
            tool_name: Name of the tool to execute
            tenant_id: Tenant ID (for audit/permissions)
            **kwargs: Tool-specific arguments
            
        Returns:
            Dict containing tool execution result
        """
        url = f"{self.base_url}/api/voice/tools/{tool_name}"
        payload = {"tenant_id": tenant_id, **kwargs}
        
        try:
            logger.debug(f"Executing tool: {tool_name}")
            response = await self.client.post(url, json=payload)
            response.raise_for_status()
            result = response.json()
            logger.info(f"Tool {tool_name} executed successfully")
            return result
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error executing tool {tool_name}: {e.response.status_code} - {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Error executing tool {tool_name}: {e}")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        reraise=True
    )
    async def save_conversation_batch(self, session_id: str, messages: List[Dict]) -> Dict:
        """
        Batch save conversation messages to Main App.
        
        Args:
            session_id: Session ID
            messages: List of message dicts with role, content, timestamp
            
        Returns:
            Dict containing save status:
            {
                "status": "ok",
                "count": int
            }
        """
        url = f"{self.base_url}/api/voice/conversation/append"
        payload = {
            "session_id": session_id,
            "messages": messages
        }
        
        try:
            logger.debug(f"Saving {len(messages)} conversation messages")
            response = await self.client.post(url, json=payload)
            response.raise_for_status()
            result = response.json()
            logger.info(f"Saved {len(messages)} messages for session {session_id}")
            return result
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error saving conversation: {e.response.status_code} - {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Error saving conversation: {e}")
            raise
    
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        reraise=True
    )
    async def get_caller_context(self, phone_number: str) -> Dict:
        """
        Get conversation context for returning caller.
        
        Args:
            phone_number: Caller's phone number
            
        Returns:
            Dict containing caller context:
            {
                "is_new_customer": bool,
                "customer_facts": dict,
                "recent_conversation": str,
                "previous_interactions": int
            }
        """
        url = f"{self.base_url}/api/voice/conversation/context/{phone_number}"
        
        try:
            logger.debug(f"Fetching caller context for {phone_number}")
            response = await self.client.get(url)
            response.raise_for_status()
            context = response.json()
            logger.info(f"Caller context retrieved, is_new={context.get('is_new_customer')}")
            return context
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching caller context: {e.response.status_code} - {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Error fetching caller context: {e}")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        reraise=True
    )
    async def notify_call_complete(self, session_id: str, call_sid: str, duration_seconds: int) -> Dict:
        """
        Notify Main App that call has ended.
        Triggers call summary generation and cleanup.
        
        Args:
            session_id: Session ID
            call_sid: Twilio call SID
            duration_seconds: Call duration in seconds
            
        Returns:
            Dict containing completion status:
            {
                "status": "ok"
            }
        """
        url = f"{self.base_url}/api/voice/conversation/complete"
        payload = {
            "session_id": session_id,
            "call_sid": call_sid,
            "duration_seconds": duration_seconds
        }
        
        try:
            logger.debug(f"Notifying call complete: {call_sid}")
            response = await self.client.post(url, json=payload)
            response.raise_for_status()
            result = response.json()
            logger.info(f"Call completion notification sent for {call_sid}")
            return result
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error notifying call complete: {e.response.status_code} - {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Error notifying call complete: {e}")
            raise
    
    async def close(self):
        """Close the HTTP client connection."""
        await self.client.aclose()
        logger.info("MainAppClient closed")
