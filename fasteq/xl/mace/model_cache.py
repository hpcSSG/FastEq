"""Cache the host-side model inputs of an isolated Symmetrix-XL service.

A worker owns its calculator, native weights and CUDA context. Only the
losslessly serialized JSON tree, native metadata and canonical fingerprint
are persisted. Loading the module itself needs no GPU or XL installation.
"""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from threading import RLock
from time import perf_counter
from unittest.mock import patch

_SCHEMA = 1
_INIT_LOCK = RLock()


@contextmanager
def _writer(root):
    """Serialize cache misses across workers. Closing the handle releases the lock."""
    with (root / ".lock").open("a+b") as stream:
        if os.name == "posix":
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
        elif os.name == "nt":
            import errno
            import msvcrt
            import time

            # Large exports can take longer than LK_LOCK's ten retries.
            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(0.05)
        else:
            raise NotImplementedError("XL cache locking requires POSIX or Windows")
        yield


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _signature(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _publish(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(hashlib.sha256(payload).hexdigest().encode())
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _prepare(path, root, runtime, read_model, read_metadata, fingerprint):
    import msgpack

    start = perf_counter()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or root.is_symlink()
        or (os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o077))
    ):
        raise PermissionError(f"Expected a private XL cache directory: {root}")
    sig = _signature(path)
    sha = _sha(path)
    identity = dict(
        schema=_SCHEMA,
        sha256=sha,
        runtime=runtime,
        python=list(sys.version_info[:2]),
        msgpack=".".join(map(str, msgpack.version)),
    )
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    target = root / (key + ".mpk")
    stats = dict(
        cache_state="hit",
        cache_key=key,
        model_sha=sha,
        read_json_s=0.0,
        metadata_s=0.0,
        fingerprint_s=0.0,
        unpack_s=0.0,
    )

    def lookup():
        if not target.exists():
            return None
        before = perf_counter()
        try:
            if (
                target.is_symlink()
                or not target.is_file()
                or target.stat().st_size > 2 * sig[2] + 16 * 1024 ** 2
            ):
                raise ValueError("Unexpected XL cache file")
            raw = target.read_bytes()
            payload = memoryview(raw)[64:]
            if raw[:64] != hashlib.sha256(payload).hexdigest().encode():
                raise ValueError("XL cache checksum mismatch")
            item = msgpack.unpackb(payload, raw=False, strict_map_key=True)
            if (
                not isinstance(item, dict)
                or item["key"] != key
                or not isinstance(item["model"], dict)
                or not isinstance(item["metadata"], dict)
                or not isinstance(item["fingerprint"], str)
                or len(item["fingerprint"]) != 64
            ):
                raise ValueError("Invalid XL model cache")
        except (ValueError, KeyError, TypeError, OverflowError, msgpack.UnpackException) as exc:
            stats["invalid_cache"] = type(exc).__name__
            return None
        stats["unpack_s"] = perf_counter() - before
        return item

    item = lookup()
    if item is None:
        # Another worker may finish building this entry while we wait.
        with _writer(root):
            item = lookup()
            if item is None:
                stats["cache_state"] = "rebuilt" if target.exists() else "built"
                t = perf_counter()
                model = read_model(path)
                stats["read_json_s"] = perf_counter() - t
                t = perf_counter()
                metadata = read_metadata(path)
                stats["metadata_s"] = perf_counter() - t
                if not isinstance(model, dict) or not isinstance(metadata, dict):
                    raise ValueError("Expected an XL JSON model and native metadata")
                t = perf_counter()
                value = fingerprint({"model_file": model})
                stats["fingerprint_s"] = perf_counter() - t
                item = dict(key=key, model=model, metadata=metadata, fingerprint=value)
                if _signature(path) != sig:
                    raise RuntimeError("XL model changed while building the cache")
                _publish(target, msgpack.packb(item, use_bin_type=True, use_single_float=False))
    if _signature(path) != sig:
        raise RuntimeError("XL model changed while reading the cache")
    stats.update(
        prepare_s=perf_counter() - start,
        fingerprint=item["fingerprint"],
        payload_bytes=target.stat().st_size,
    )
    return item, stats, sig


@contextmanager
def _bind_loaders(model, directory, runtime, cls, artifacts):
    # These three calls are only used while constructing one calculator.
    # Match both the file and the exact in-memory tree before reusing a fingerprint.
    old_read, old_metadata = cls._read_json_model, cls._json_metadata
    old_fp = artifacts._canonical_fingerprint
    item, stats, sig = _prepare(model, directory, runtime, old_read, old_metadata, old_fp)
    stats.update(model_hits=0, metadata_hits=0, fingerprint_hits=0)

    def read(path):
        if Path(path).resolve() != model:
            return old_read(path)
        stats["model_hits"] += 1
        return item["model"]

    def metadata(path):
        if Path(path).resolve() != model:
            return old_metadata(path)
        stats["metadata_hits"] += 1
        return dict(item["metadata"])

    def fingerprint(value):
        if isinstance(value, dict) and len(value) == 1 and value.get("model_file") is item["model"]:
            stats["fingerprint_hits"] += 1
            return item["fingerprint"]
        return old_fp(value)

    with ExitStack() as stack:
        stack.enter_context(patch.object(cls, "_read_json_model", staticmethod(read)))
        stack.enter_context(patch.object(cls, "_json_metadata", staticmethod(metadata)))
        stack.enter_context(patch.object(artifacts, "_canonical_fingerprint", fingerprint))
        yield stats
    if _signature(model) != sig:
        raise RuntimeError("XL model changed during calculator initialization")


@contextmanager
def cached_xl_model(model_file, directory):
    """Use inside a dedicated XL worker around one calculator construction.

    Requires msgpack, the XL 0.3.0 whole-module API and a JSON export. All hooks
    are restored before inference. Do not construct unrelated calculators in
    other threads of this process while inside the context.

    Use a private directory shared by workers of the same user. The yielded
    dictionary includes cache_state, timings and the three loader hit counts.
    """
    import symmetrix

    with _INIT_LOCK:
        symmetrix.load_backend()
        from symmetrix import calculator, foundation_pipeline_artifact, symmetrix as native

        extension = sys.modules[native._model_metadata.__module__]
        runtime = [
            _sha(module.__file__)
            for module in (calculator, foundation_pipeline_artifact, extension)
        ]
        model = Path(model_file).resolve(strict=True)
        with _bind_loaders(
            model, Path(directory), runtime, calculator.Symmetrix, foundation_pipeline_artifact
        ) as stats:
            yield stats
