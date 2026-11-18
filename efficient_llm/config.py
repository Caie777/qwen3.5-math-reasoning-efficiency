"""Validated, dependency-free model registry with separate ignored local overrides."""
from dataclasses import asdict, dataclass, fields
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LLAMA_SERVER = ROOT / "third_party/llama.cpp/bin/llama-server"
BACKENDS = ("transformers", "vllm", "llama_cpp")


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    backend: str
    model_path: str = ""
    adapter_path: str | None = None
    base_url: str = "http://127.0.0.1:8080/v1"
    served_model: str = "qwen35"
    threads: int = 4
    context_length: int = 2048
    seed: int = 3407
    revision: str | None = None
    quantization: str = "unquantized"
    enabled: bool = True
    llama_server_path: str | None = None

    def __post_init__(self):
        if self.backend not in BACKENDS:
            raise ValueError(f"unsupported backend: {self.backend}")
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("model_id must be nonempty")
        for key in ("threads", "context_length"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be boolean")
        for key in ("model_path", "base_url", "served_model", "quantization"):
            if not isinstance(getattr(self, key), str):
                raise ValueError(f"{key} must be a string")
        for key in ("adapter_path", "revision"):
            if getattr(self, key) is not None and not isinstance(getattr(self, key), str):
                raise ValueError(f"{key} must be a string or null")
        from urllib.parse import urlsplit
        url = urlsplit(self.base_url)
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password:
            raise ValueError("base_url must be an HTTP(S) URL without credentials")
        if url.query or url.fragment:
            raise ValueError("base_url must not contain query or fragment")
        if url.port is not None and url.port < 1:
            raise ValueError("base_url port must be 1..65535")
        if not self.served_model.strip():
            raise ValueError("served_model must be nonempty")
        if self.adapter_path and self.backend != "transformers":
            raise ValueError("adapter_path is supported only by the Transformers backend")
        if self.llama_server_path is not None:
            if self.backend != "llama_cpp":
                raise ValueError("llama_server_path is supported only by the llama_cpp backend")
            if not isinstance(self.llama_server_path, str) or not Path(self.llama_server_path).is_absolute():
                raise ValueError("llama_server_path must be an absolute executable path")

    @property
    def llama_server_executable(self):
        return Path(self.llama_server_path or DEFAULT_LLAMA_SERVER)

    def as_public_dict(self):
        """No private filesystem paths or endpoint hostnames in portable run metadata."""
        data = asdict(self)
        data["model_path"] = "<local model configured>" if self.model_path else None
        data["adapter_path"] = "<local adapter configured>" if self.adapter_path else None
        data["base_url"] = "<configured HTTP endpoint>" if self.backend != "transformers" else None
        data["llama_server_path"] = (
            "<local executable override>" if self.llama_server_path else
            "third_party/llama.cpp/bin/llama-server" if self.backend == "llama_cpp" else None
        )
        return data


def _read_object(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"configuration must be an object: {path}")
    return value


def load_config(model_id, local_config=None, registry=None):
    """Paths are resolved against their config file, never the caller's cwd.

    Public registry is strict; local JSON is {"models": {"qwen35-4b": {...}}}.
    Environment substitutions must resolve; there is no implicit model download.
    """
    registry = Path(registry or ROOT / "configs/models.json").resolve()
    data = _read_object(registry)
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1 or not isinstance(data.get("models"), dict):
        raise ValueError("expected model registry schema_version=1 and models object")
    if model_id not in data["models"]:
        raise ValueError(f"unknown model_id {model_id!r}; available: {', '.join(data['models'])}")
    if not isinstance(data["models"][model_id], dict):
        raise ValueError("model registry entry must be an object")
    raw = dict(data["models"][model_id])
    source = {key: registry.parent for key in raw}
    if local_config:
        local = Path(local_config).resolve()
        overrides = _read_object(local)
        if set(overrides) - {"models"} or not isinstance(overrides.get("models"), dict):
            raise ValueError("local config must contain only a models object")
        unknown_models = set(overrides["models"]) - set(data["models"])
        if unknown_models:
            raise ValueError(f"unknown local model ids: {sorted(unknown_models)}")
        override = overrides["models"].get(model_id, {})
        if not isinstance(override, dict):
            raise ValueError("model override must be an object")
        raw.update(override)
        source.update({key: local.parent for key in override})
    allowed = {f.name for f in fields(ModelConfig)} - {"model_id"}
    if set(raw) - allowed:
        raise ValueError(f"unknown model config keys: {sorted(set(raw) - allowed)}")
    if "backend" not in raw:
        raise ValueError("model config requires backend")
    for key in ("model_path", "adapter_path", "llama_server_path"):
        value = raw.get(key)
        if value:
            if not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
            value = os.path.expanduser(os.path.expandvars(value))
            if "$" in value:
                raise ValueError(f"unresolved environment variable in {key}")
            path = Path(value)
            raw[key] = str((source[key] / path).resolve() if not path.is_absolute() else path.resolve())
    return ModelConfig(model_id=model_id, **raw)


def require_local_assets(config):
    if not config.enabled:
        raise ValueError(f"{config.model_id} is reserved/disabled; no experiment is allowed")
    if not config.model_path:
        raise ValueError("model_path is not configured; provide --local-config with an existing local model")
    model = Path(config.model_path)
    if config.backend == "llama_cpp":
        if not model.is_file() or model.suffix.lower() != ".gguf":
            raise ValueError("llama_cpp requires an existing local .gguf file")
    elif not model.is_dir():
        raise ValueError("Transformers/vLLM model_path must be an existing local model directory")
    if config.adapter_path and not Path(config.adapter_path).is_dir():
        raise ValueError("adapter_path must be an existing local directory")
