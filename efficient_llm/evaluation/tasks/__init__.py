"""One TaskAdapter per benchmark. Importing this package registers all four.

Each module is stdlib-only; nothing here touches a model library.
"""
from efficient_llm.core.benchmark import adapter_class, adapter_names, create_adapter, register_adapter

from efficient_llm.evaluation.tasks import arc, gsm8k, math, svamp  # noqa: F401  (registers adapters)

__all__ = ["adapter_class", "adapter_names", "create_adapter", "register_adapter", "gsm8k", "math", "svamp", "arc"]
