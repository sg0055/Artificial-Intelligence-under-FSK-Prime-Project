# src/caching/cache_manager.py
"""
In-memory LRU caching for performance optimization.
"""

from dataclasses import dataclass
from typing import Optional, Any
import hashlib
import json
import time
from functools import wraps

from src.config import settings


@dataclass
class CacheEntry:
    """Cached item with metadata."""
    key: str
    value: Any
    created_at: float
    ttl: int
    hits: int = 0


class CacheManager:
    """
    In-memory LRU cache with TTL eviction.
    
    Cached items:
    - Query embeddings
    - Retrieval results
    - Generated responses (careful with staleness)
    """
    
    def __init__(
        self,
        max_memory_items: int = 1000,
        default_ttl: int = 3600
    ):
        self.max_memory_items = max_memory_items if max_memory_items is not None else settings.cache.max_cache_size
        self.default_ttl = default_ttl
        
        # In-memory cache
        self._memory_cache: dict[str, CacheEntry] = {}
        self._access_order: list[str] = []  # For LRU
                
    def _compute_key(self, prefix: str, *args) -> str:
        """Compute cache key from inputs."""
        key_data = json.dumps(args, sort_keys=True, default=str)
        key_hash = hashlib.md5(key_data.encode()).hexdigest()
        return f"{prefix}:{key_hash}"
    
    def get(self, key: str) -> Optional[Any]:
        """Get item from in-memory cache."""
        if not settings.cache.enabled:
            return None

        if key in self._memory_cache:
            entry = self._memory_cache[key]
            # Check TTL
            if time.time() - entry.created_at < entry.ttl:
                entry.hits += 1
                self._touch(key)
                return entry.value
            else:
                # Expired
                del self._memory_cache[key]
                if key in self._access_order:
                    self._access_order.remove(key)
                
        return None
    
    def set(
        self, 
        key: str, 
        value: Any, 
        ttl: int = None
    ) -> None:
        """Set item in in-memory cache."""
        if not settings.cache.enabled:
            return

        ttl = ttl if ttl is not None else self.default_ttl
        self._set_memory(key, value, ttl)
                
    def _set_memory(self, key: str, value: Any, ttl: int):
        """Set in memory cache with LRU eviction."""
        if key in self._memory_cache:
            if key in self._access_order:
                self._access_order.remove(key)
        else:
            # Evict oldest if at capacity
            while len(self._memory_cache) >= self.max_memory_items and self._access_order:
                oldest_key = self._access_order.pop(0)
                self._memory_cache.pop(oldest_key, None)
                
        self._memory_cache[key] = CacheEntry(
            key=key,
            value=value,
            created_at=time.time(),
            ttl=ttl
        )
        self._access_order.append(key)
        
    def _touch(self, key: str):
        """Update access order for LRU."""
        if key in self._access_order:
            self._access_order.remove(key)
            self._access_order.append(key)
            
    def invalidate(self, pattern: str = None):
        """Invalidate cache entries."""
        if pattern:
            keys_to_remove = [
                k for k in self._memory_cache 
                if pattern in k
            ]
            for key in keys_to_remove:
                del self._memory_cache[key]
                if key in self._access_order:
                    self._access_order.remove(key)
        else:
            self._memory_cache.clear()
            self._access_order.clear()
                
    def get_stats(self) -> dict:
        """Get cache statistics."""
        total_hits = sum(e.hits for e in self._memory_cache.values())
        return {
            'memory_items': len(self._memory_cache),
            'total_hits': total_hits,
        }


def cached(prefix: str, ttl: int = 3600):
    """Decorator for caching function results."""
    def decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            if not hasattr(self, 'cache') or self.cache is None:
                return func(self, *args, **kwargs)
                
            # Compute cache key
            key = self.cache._compute_key(prefix, args, kwargs)
            
            # Try cache
            cached_result = self.cache.get(key)
            if cached_result is not None:
                return cached_result
                
            # Execute and cache
            result = func(self, *args, **kwargs)
            self.cache.set(key, result, ttl)
            return result
            
        return wrapper
    return decorator
