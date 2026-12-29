"""Text -> 384-number unit vectors, in batches, with a permanent cache keyed by content."""

import hashlib
import threading
from functools import lru_cache

import numpy as np

from core import config as C

# bge models are trained with this instruction on the question side only
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_lock = threading.Lock()


class ModelError(RuntimeError):
    """A model is unavailable. The message is safe to show to the user."""


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    TextEmbedding.add_custom_model(
        model=C.EMBED_MODEL, pooling=PoolingType.CLS, normalization=True,
        sources=ModelSource(hf=C.EMBED_MODEL), dim=C.EMBED_DIM, model_file="onnx/model.onnx",
    )
    kwargs = {"specific_model_path": C.EMBED_MODEL_PATH} if C.EMBED_MODEL_PATH else {}
    return TextEmbedding(C.EMBED_MODEL, cache_dir=str(C.DATA_DIR / "models"), **kwargs)


def embed(texts: list[str]) -> np.ndarray:
    """(n, 384) unit vectors, so a dot product IS the cosine similarity."""
    with _lock:
        try:
            model = _model()
        except Exception as e:  # the first run downloads about 130 MB from Hugging Face
            _model.cache_clear()
            raise ModelError("The embedding model could not be loaded. The first run needs internet access.") from e
        m = np.array(list(model.embed(texts, batch_size=32)), dtype="float32")
    return m / np.linalg.norm(m, axis=1, keepdims=True)


@lru_cache(maxsize=512)
def embed_query(text: str) -> np.ndarray:
    return embed([QUERY_PREFIX + text])[0]


def embed_chunks(texts: list[str], store) -> tuple[np.ndarray, int]:
    """Embed only the texts never seen before. Returns the vectors and how many were newly computed."""
    if not texts:
        return np.empty((0, C.EMBED_DIM), dtype="float32"), 0
    keys = [hashlib.sha256(f"{C.EMBED_MODEL}\n{t}".encode()).hexdigest() for t in texts]
    known = store.get_vectors(keys)
    new = {k: t for k, t in zip(keys, texts) if k not in known}
    if new:
        fresh = dict(zip(new, embed(list(new.values()))))
        store.put_vectors(fresh)
        known |= fresh
    return np.stack([known[k] for k in keys]), len(new)
