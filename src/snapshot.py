"""A single commit point for a local IndexFlatIP generation and its metadata."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
import struct

from filelock import FileLock
import numpy as np

MAGIC = b"RAG2\n"
SCHEMA = 2


def atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(path) + ".lock", timeout=10)


def revision(path):
    return sha256(path.read_bytes()).hexdigest() if path.exists() else None


def check(store, meta):
    if revision(meta) != store.revision:
        raise ValueError("Index changed in another session. Reload before writing.")


def commit(store, idx, meta):
    idx.parent.mkdir(parents=True, exist_ok=True)
    with lock(meta):
        check(store, meta)
        if len({c.get("chunk_id") for c in store.chunks}) != len(store.chunks):
            raise ValueError("Duplicate chunk IDs cannot be persisted.")
        if idx.exists() and not meta.exists() and idx.read_bytes() != MAGIC:
            raise ValueError("Unpaired index. Restore the matching metadata.")
        # New stores have a stable anchor. Legacy stores retain the old flat
        # file until the new metadata has committed.
        new = not idx.exists()
        generation = uuid4().hex
        vectors = store.index.reconstruct_n(0, store.size).astype("<f4", copy=False).tobytes()
        payload = dict(
            schema=SCHEMA,
            generation=generation,
            model=store.model_name,
            dimension=store.dimension,
            chunks=store.chunks,
            structure={
                k: {a: b for a, b in d.items() if not a.startswith("_")}
                for k, d in store.structure.items()
            },
            digest=sha256(vectors).hexdigest(),
        )
        content = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        data = b'{"checksum":"' + sha256(content).hexdigest().encode() + b'","payload":' + content + b"}"
        dest = idx.with_name(idx.name + "." + generation)
        atomic(dest, vectors)
        try:
            if new:
                atomic(idx, MAGIC)
            atomic(meta, data)
        except OSError:
            dest.unlink(missing_ok=True)
            if new and not meta.exists():
                idx.unlink(missing_ok=True)
            raise
        store.revision = sha256(data).hexdigest()
        if idx.stat().st_size != len(MAGIC):
            atomic(idx, MAGIC)
        prune(idx, dest)


def prune(idx, keep=None):
    import re

    for p in idx.parent.glob(idx.name + ".*"):
        if p != keep and re.fullmatch("[a-f0-9]{32}", p.suffix[1:]):
            p.unlink(missing_ok=True)


def read(idx, meta):
    with lock(meta):
        raw = meta.read_bytes()
        rev = sha256(raw).hexdigest()
        data = json.loads(raw)
        if "payload" in data:
            content = raw.partition(b',"payload":')[2][:-1]
            if sha256(content).hexdigest() != data["checksum"]:
                raise ValueError("Metadata checksum mismatch")
            data = data["payload"]
            if data["schema"] != SCHEMA or uuid_hex(data["generation"]) != data["generation"]:
                raise ValueError("Unsupported index version")
            if idx.read_bytes() != MAGIC:
                # Interrupted legacy migration: the committed generation is authoritative.
                if not idx.read_bytes().startswith(b"IxFI"):
                    raise ValueError("Invalid index anchor")
            vectors = idx.with_name(idx.name + "." + data["generation"]).read_bytes()
            if sha256(vectors).hexdigest() != data["digest"]:
                raise ValueError("Vector checksum mismatch")
        else:
            # Trusted local migration only. Parse the fixed-length flat header,
            # never dispatch an arbitrary serialized object to FAISS.
            blob = idx.read_bytes()
            if blob[:4] != b"IxFI" or len(blob) < 45:
                raise ValueError("Unsupported legacy index")
            dim, n = struct.unpack_from("<iq", blob, 4)
            if (dim, n) != (data["dimension"], len(data["chunks"])) or struct.unpack_from(
                "<Q", blob, 37
            )[0] != dim * n:
                raise ValueError("Invalid flat header")
            vectors = blob[45:]
        dim = data["dimension"]
        rows = data["chunks"]
        if "structure" in data:
            authorized = {r["document_id"] for r in rows}
            if not set(data["structure"]).issubset(authorized):
                raise ValueError("Unmatched section owner")
        if not 0 < dim <= 65536 or len(vectors) != 4 * dim * len(rows):
            raise ValueError("Invalid vector shape")
        if len({c["chunk_id"] for c in rows}) != len(rows):
            raise ValueError("Duplicate chunk ID")
        matrix = np.frombuffer(vectors, dtype="<f4").reshape(len(rows), dim)
        if not np.isfinite(matrix).all():
            raise ValueError("Invalid vectors")
        return data, matrix, rev


def uuid_hex(value):
    from uuid import UUID

    return UUID(value).hex
