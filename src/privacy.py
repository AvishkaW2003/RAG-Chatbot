"""Bind storage to the verified OIDC principal, never to an upload or query string."""

from dataclasses import replace
from hashlib import sha256


def private_config(cfg, issuer, subject):
    if not issuer or not subject:
        raise PermissionError("A verified issuer and subject are required")
    owner = sha256((issuer + "\0" + subject).encode()).hexdigest()
    root = cfg.storage_dir / "users" / owner
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return replace(
        cfg,
        storage_dir=root,
        vector_index_path=root / "vector_index.faiss",
        chunks_metadata_path=root / "chunks.json",
    )


def valid_history(messages, allowed):
    if not isinstance(messages, list):
        return []
    for msg in messages:
        if (
            not isinstance(msg, dict)
            or msg.get("role") not in {"assistant", "user"}
            or not isinstance(msg.get("content"), str)
        ):
            return []
        if msg.get("route") and not set(msg["route"].get("documents", [])).issubset(allowed):
            return []
        for source in msg.get("sources", []):
            if source.get("document_id") not in allowed:
                return []
    return messages
