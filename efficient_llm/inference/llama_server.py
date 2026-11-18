"""Read-only llama-server observations using the b12257 API response shape."""
import hashlib
import json
from pathlib import PurePath
from urllib.error import URLError
from urllib.request import Request


def _get(opener, base_url, path):
    request = Request(base_url + path, headers={"Accept": "application/json"})
    try:
        with opener.open(request, timeout=10) as response:
            data = json.load(response)
    except (URLError, OSError, ValueError) as exc:
        raise ValueError(f"llama_cpp {path} check failed: {exc}") from exc
    if not isinstance(data, dict) or data.get("error"):
        raise ValueError(f"llama_cpp {path} did not return a valid status object")
    return data


def _positive(value):
    return value if type(value) is int and value > 0 else None


def _text(value):
    return value if isinstance(value, str) and value else None


def probe_llama_server(opener, api_base, served_alias, local_model_path):
    """Read health, registered alias and runtime properties; never infer weights identity."""
    root = api_base.removesuffix("/v1")
    health = _get(opener, root, "/health")
    if health.get("status") != "ok":
        raise ValueError("llama_cpp /health did not report status=ok")
    model_list = _get(opener, api_base, "/models").get("data")
    model = next((entry for entry in model_list
                  if isinstance(entry, dict) and entry.get("id") == served_alias), None) if isinstance(model_list, list) else None
    if model is None:
        raise ValueError("configured served_model is absent from /v1/models")
    props = _get(opener, root, "/props")
    if props.get("model_alias") != served_alias:
        raise ValueError("configured served_model does not match /props model_alias")
    generation = props.get("default_generation_settings")
    generation = generation if isinstance(generation, dict) else {}
    model_meta = model.get("meta")
    model_meta = model_meta if isinstance(model_meta, dict) else {}
    # Keep only tested and stable fields, not startup timestamps or template text.
    meta = {key: _positive(model_meta.get(key)) for key in
            ("n_ctx", "n_ctx_train", "n_vocab", "n_embd", "n_params", "size")}
    meta["ftype"] = _text(model_meta.get("ftype"))
    template = _text(props.get("chat_template"))
    reported_path = _text(props.get("model_path"))
    return {
        "reachable": True,
        "health": health["status"],
        "served_alias_found": True,
        "served_alias": served_alias,
        "server_version": _text(props.get("build_info")),
        "context_length": _positive(generation.get("n_ctx")),
        "total_slots": _positive(props.get("total_slots")),
        "model_ftype": _text(props.get("model_ftype")),
        "model_meta": meta,
        "reported_model_basename": PurePath(reported_path).name if reported_path else None,
        "reported_model_path_sha256": hashlib.sha256(reported_path.encode("utf-8")).hexdigest() if reported_path else None,
        "reported_model_path_matches_config": (PurePath(reported_path) == PurePath(local_model_path)
                                               if reported_path and local_model_path else None),
        "chat_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest() if template else None,
        "weights_identity_verified": False,
        "weights_identity": "Server reports alias/path/metadata, not a digest of loaded model bytes",
    }
