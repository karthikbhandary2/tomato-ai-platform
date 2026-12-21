import hashlib
import secrets


def generate_api_key() -> tuple[str, str, str]:
    """Return (plaintext_key, key_prefix, sha256_hash)."""
    raw = secrets.token_urlsafe(32)
    plaintext = f"tmt_{raw}"
    return plaintext, plaintext[:12], hash_api_key(plaintext)


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()
