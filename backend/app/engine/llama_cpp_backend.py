"""Compatibility import for older integrations. Use BhramaEngineBackend in new code."""
from .bhrama_backend import BhramaEngineBackend, record_latency

LlamaCppServerBackend = BhramaEngineBackend
__all__ = ["LlamaCppServerBackend", "record_latency"]
