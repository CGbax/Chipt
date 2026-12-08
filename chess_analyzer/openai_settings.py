"""Read an environment key or store it with Windows user protection."""

from contextlib import suppress
import ctypes
import os
from pathlib import Path
import tempfile


DEFAULT_MODEL = "gpt-6.1-terra"


class _Blob(ctypes.Structure):
    _fields_ = (("cbData", ctypes.c_uint32), ("pbData", ctypes.POINTER(ctypes.c_ubyte)))


def _windows_key_path():
    root = os.environ.get("LOCALAPPDATA")
    if os.name == "nt" and root:
        return Path(root) / "Stockfish Studio" / "openai-key.bin"
    return None


def _user_protection(data, *, encrypt):
    source = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    plain = _Blob(len(data), source)
    result = _Blob()
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    release = ctypes.WinDLL("kernel32").LocalFree
    release.argtypes = (ctypes.c_void_p,)
    release.restype = ctypes.c_void_p
    transform = crypt.CryptProtectData if encrypt else crypt.CryptUnprotectData
    transform.argtypes = (ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                          ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(_Blob))
    transform.restype = ctypes.c_int
    # Current-user protection and no credential dialog during phone-only startup.
    if not transform(ctypes.byref(plain), None, None, None, None, 1, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.pbData, result.cbData)
    finally:
        release(result.pbData)


def normalize_api_key(value):
    key = value.strip()
    if key and (len(key) > 512 or not key.isascii() or any(not 33 <= ord(c) <= 126 for c in key)):
        raise ValueError("کلید API معتبر نیست.")
    return key


def load_api_key():
    with suppress(ValueError):
        key = normalize_api_key(os.environ.get("OPENAI_API_KEY", ""))
        if key:
            return key
    path = _windows_key_path()
    if path:
        with suppress(OSError, ValueError):
            data = path.read_bytes()
            if 0 < len(data) <= 8192:
                return normalize_api_key(_user_protection(data, encrypt=False).decode("ascii"))
    return ""


def save_api_key(key):
    """Return whether the key was stored for subsequent sessions."""
    key = normalize_api_key(key)
    path = _windows_key_path()
    if path is None:
        return False
    if not key:
        path.unlink(missing_ok=True)
        return True
    protected = _user_protection(key.encode("ascii"), encrypt=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as copy:
        temporary = Path(copy.name)
    try:
        temporary.write_bytes(protected)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def model_name():
    return os.environ.get("CHESS_OPENAI_MODEL", "").strip() or DEFAULT_MODEL
