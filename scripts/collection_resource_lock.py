"""Exclusive capture resource locks shared with the RM65 collector."""

from contextlib import ExitStack
import hashlib
from pathlib import Path


def claim(stack: ExitStack, resource: str) -> None:
    import fcntl

    path = Path("/tmp") / ("rm65-collection-" + hashlib.sha256(resource.encode()).hexdigest()[:20] + ".lock")
    try:
        handle = stack.enter_context(path.open("a"))
    except PermissionError:
        # Linux flock also supports exclusive locks on read-only descriptors.
        # Reuse another user's lock inode so cross-account exclusion is kept.
        handle = stack.enter_context(path.open("r"))
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"resource already used by another collector: {resource}") from exc
