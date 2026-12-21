"""Memorg: Hierarchical Context Management System for LLMs."""

import importlib.metadata as _metadata

from .llm import LLMClient, OpenAIClient
from .main import MemorgSystem
from .retention import RetentionPolicy, ErasureReport
from .models import Session, Conversation, Topic, Exchange, Entity
from .context_store import ContextStore
from .context_manager import ContextManager
from .retrieval import RetrievalSystem
from .window_optimizer import ContextWindowOptimizer

__all__ = [
    "MemorgSystem",
    "LLMClient",
    "OpenAIClient",
    "RetentionPolicy",
    "ErasureReport",
    "Session", 
    "Conversation",
    "Topic",
    "Exchange",
    "Entity",
    "ContextStore",
    "ContextManager",
    "RetrievalSystem",
    "ContextWindowOptimizer"
]

try:
    __version__ = _metadata.version("memorg")
except _metadata.PackageNotFoundError:  # not installed, e.g. running from a source checkout
    __version__ = "0.0.0"
