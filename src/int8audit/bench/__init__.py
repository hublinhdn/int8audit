"""Deployment cost: model size and CPU latency."""
from .desktop import Latency, latency_round_robin, size_mb

__all__ = ["Latency", "latency_round_robin", "size_mb"]
