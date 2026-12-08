"""Encrypt and decrypt 128-dimensional SFace embeddings at rest."""

from __future__ import annotations

import os

import numpy as np
from cryptography.fernet import Fernet, InvalidToken

from src.errors import EmbeddingCryptoError
from src.security.key_manager import load_or_create_key


class EmbeddingCipher:
    """Fernet wrapper for float32 embedding BLOBs.

    Fernet provides authenticated encryption, so a modified ciphertext is
    rejected rather than silently decrypted into a wrong vector.
    """

    def __init__(self, key: bytes, *, dimension: int = 128):
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = int(dimension)
        try:
            self._fernet = Fernet(key)
        except (ValueError, TypeError) as exc:
            raise EmbeddingCryptoError("Invalid Fernet encryption key") from exc

    @classmethod
    def from_key_file(
        cls,
        path: str | os.PathLike[str] | None = None,
        *,
        dimension: int = 128,
        create: bool = True,
    ) -> "EmbeddingCipher":
        key = load_or_create_key(path) if create else _load(path)
        return cls(key, dimension=dimension)

    def encrypt(self, embedding: np.ndarray) -> bytes:
        vector = self._validate(embedding)
        raw = np.ascontiguousarray(vector, dtype="<f4").tobytes(order="C")
        try:
            return self._fernet.encrypt(raw)
        except Exception as exc:  # Fernet should not fail, but never leak data
            raise EmbeddingCryptoError(f"Embedding encryption failed: {exc}") from exc

    def decrypt(self, token: bytes) -> np.ndarray:
        if not isinstance(token, (bytes, bytearray, memoryview)):
            raise EmbeddingCryptoError("Encrypted embedding must be bytes")
        try:
            raw = self._fernet.decrypt(bytes(token))
        except InvalidToken as exc:
            raise EmbeddingCryptoError(
                "Embedding decryption failed: wrong key or modified ciphertext"
            ) from exc
        expected_bytes = self.dimension * 4
        if len(raw) != expected_bytes:
            raise EmbeddingCryptoError(
                f"Decrypted embedding has {len(raw)} bytes; expected {expected_bytes}"
            )
        vector = np.frombuffer(raw, dtype="<f4").copy()
        if not np.all(np.isfinite(vector)):
            raise EmbeddingCryptoError("Decrypted embedding contains non-finite values")
        return vector.reshape(1, self.dimension)

    def _validate(self, embedding: np.ndarray) -> np.ndarray:
        array = np.asarray(embedding, dtype=np.float32)
        if array.size != self.dimension:
            raise EmbeddingCryptoError(
                f"Embedding must contain {self.dimension} values, got {array.size}"
            )
        array = array.reshape(-1)
        if not np.all(np.isfinite(array)):
            raise EmbeddingCryptoError("Embedding contains NaN or infinite values")
        return array


def _load(path: str | os.PathLike[str] | None) -> bytes:
    from src.security.key_manager import load_key

    return load_key(path)
