"""Inference-layer utilities that do not load a model themselves.

``efficient_llm.backends`` owns generation adapters; this package owns the
measurement layer around them. Nothing here imports torch at import time.
"""
__all__ = []
