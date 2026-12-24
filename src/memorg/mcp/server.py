"""
MCP Server implementation for the Memorg system.
This module exposes the Memorg functionality as an MCP (Model Context Protocol) server.
"""
import asyncio
import logging
import sys
from typing import Dict, Any, Literal, Optional
from fastmcp import FastMCP
from fastmcp.resources import FileResource
from dotenv import load_dotenv

from ..llm import LLMClient
from ..main import MemorgSystem
from .._runtime import make_system

logger = logging.getLogger(__name__)

class MemorgMCP:
    """MCP Server wrapper for the Memorg system."""
    
    def __init__(self, db_path: str = "memorg.db", llm_client: Optional[LLMClient] = None):
        """Initialize the Memorg MCP server.

        ``llm_client`` selects the model provider; when omitted the
        environment selects OpenAI, an OpenAI-compatible server or Azure.
        """
        self.db_path = db_path
        self.llm_client = llm_client
        self.mcp = FastMCP("memorg")
        self.system: Optional[MemorgSystem] = None
        self._init_lock: Optional[asyncio.Lock] = None
        self._setup_routes()
    
    def _setup_routes(self):
        """Set up MCP routes for Memorg functionality."""
        # System operations
        @self.mcp.tool(name="create_session", description="Create a new Memorg session")
        async def create_session(user_id: str, config: Dict[str, Any]) -> Dict[str, Any]:
            """Create a new Memorg session"""
            system = await self._get_system()
            
            try:
                session = await system.create_session(user_id, config)
                return {
                    "session_id": session.id,
                    "created_at": session.created_at.isoformat(),
                    "user_id": session.user_id,
                    "system_config": session.system_config
                }
            except Exception as e:
                logger.error(f"Error creating session: {e}")
                raise
        
        @self.mcp.tool(name="start_conversation", description="Start a new conversation in a session")
        async def start_conversation(session_id: str) -> Dict[str, Any]:
            """Start a new conversation in a session"""
            system = await self._get_system()
            
            try:
                conversation = await system.start_conversation(session_id)
                return {
                    "conversation_id": conversation.id,
                    "created_at": conversation.created_at.isoformat(),
                    "title": conversation.title,
                    "summary": conversation.summary
                }
            except Exception as e:
                logger.error(f"Error starting conversation: {e}")
                raise
        
        @self.mcp.tool(name="add_exchange", description="Add a new exchange to a topic")
        async def add_exchange(topic_id: str, user_message: str, system_message: str) -> Dict[str, Any]:
            """Add a new exchange to a topic"""
            system = await self._get_system()
            
            try:
                exchange = await system.add_exchange(topic_id, user_message, system_message)
                return {
                    "exchange_id": exchange.id,
                    "created_at": exchange.created_at.isoformat(),
                    "user_message": exchange.user_message.raw_content,
                    "system_message": exchange.system_message.raw_content,
                    "importance_score": exchange.importance_score
                }
            except Exception as e:
                logger.error(f"Error adding exchange: {e}")
                raise
        
        # Search operations
        @self.mcp.tool(name="search_context", description="Search through conversation history")
        async def search_context(query: str, scope: str = "ALL", max_results: int = 10) -> Dict[str, Any]:
            """Search through conversation history"""
            system = await self._get_system()
            
            try:
                from ..models import SearchScope
                search_scope = SearchScope[scope] if scope in SearchScope.__members__ else SearchScope.ALL
                results = await system.search_context(query, search_scope, max_results)
                
                formatted_results = []
                for result in results:
                    formatted_results.append({
                        "score": result.score,
                        "content": getattr(result.entity, 'content', getattr(result.entity, 'title', str(result.entity))),
                        "type": result.match_type.value
                    })
                
                return {
                    "query": query,
                    "results": formatted_results,
                    "total_results": len(formatted_results)
                }
            except Exception as e:
                logger.error(f"Error searching context: {e}")
                raise
        
        # Memory operations
        @self.mcp.tool(name="get_memory_usage", description="Get current memory usage statistics")
        async def get_memory_usage() -> Dict[str, Any]:
            """Get current memory usage statistics"""
            system = await self._get_system()
            
            try:
                usage = await system.get_memory_usage()
                return {
                    "total_tokens": usage.get("total_tokens", 0),
                    "active_items": usage.get("active_items", 0),
                    "compressed_items": usage.get("compressed_items", 0),
                    "vector_count": usage.get("vector_count", 0),
                    "index_size": usage.get("index_size", 0)
                }
            except Exception as e:
                logger.error(f"Error getting memory usage: {e}")
                raise
        
        # Optimization operations
        @self.mcp.tool(name="optimize_context", description="Optimize context for token efficiency")
        async def optimize_context(content: str, max_tokens: int) -> Dict[str, Any]:
            """Optimize context for token efficiency"""
            system = await self._get_system()
            
            try:
                # Create empty entities list for optimization
                entities = []
                result = await system.optimize_context(content, entities, max_tokens)
                return {
                    "optimized_content": result,
                    "original_length": len(content),
                    "optimized_length": len(result) if isinstance(result, str) else 0
                }
            except Exception as e:
                logger.error(f"Error optimizing context: {e}")
                raise
    
    async def _get_system(self) -> MemorgSystem:
        """Return the shared MemorgSystem, building it exactly once.

        Concurrent first tool calls (SSE transport, or a client firing
        several calls at start-up) must not each build a MemorgSystem:
        two instances would open separate USearch indexes on the same
        file and the later persist could drop the other's vectors. The
        lock is created lazily, inside the running loop; creating it is
        synchronous, so racing callers cannot each create their own.
        """
        if self.system is not None:
            return self.system
        if self._init_lock is None:
            self._init_lock = asyncio.Lock()
        async with self._init_lock:
            if self.system is None:
                await self.initialize_system()
        return self.system

    async def initialize_system(self):
        """Initialize the Memorg system."""
        logger.info("Initializing Memorg system")
        try:
            self.system = make_system(self.db_path, llm_client=self.llm_client)
            logger.info("Memorg system initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Memorg system: {e}")
            raise
    
    
    
    def run(
        self,
        transport: Literal["stdio", "sse"] = "stdio",
        host: str = "127.0.0.1",
        port: int = 3000,
    ):
        """Run the MCP server."""
        if transport == "sse":
            self.mcp.settings.host = host
            self.mcp.settings.port = port
            logger.info(f"Starting Memorg MCP server (sse) on {host}:{port}")
        else:
            logger.info("Starting Memorg MCP server (stdio)")
        self.mcp.run(transport=transport)

_default_instance: Optional[MemorgMCP] = None


def __getattr__(name: str) -> Any:
    """Create the default ``memorg_mcp`` instance on first access.

    Building a FastMCP server configures the root logger, so the default
    instance is not created at import time.
    """
    global _default_instance
    if name == "memorg_mcp":
        if _default_instance is None:
            _default_instance = MemorgMCP()
        return _default_instance
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

if __name__ == "__main__":
    # Run the server when executed directly
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stderr,
        force=True,
    )
    MemorgMCP().run()