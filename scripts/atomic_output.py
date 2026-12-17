"""Shared publication of generated binary artifacts."""
import contextlib
import os
from typing import Optional


@contextlib.contextmanager
def atomic_output(out_path: str, *, preserve: Optional[os.stat_result] = None):
    """Replace a destination after a complete write to a sibling file.

    If preserve is given, keep the destination's owner, group and access bits.
    """
    tmp_path = f"{out_path}.tmp{os.getpid()}"
    if preserve is None:
        out = open(tmp_path, "xb")
    else:
        def private_opener(path, flags):
            return os.open(path, flags, preserve.st_mode & 0o600)

        out = open(tmp_path, "xb", opener=private_opener)
    try:
        with out:
            yield out
            out.flush()
            fd = out.fileno()
            if preserve is not None:
                tmp_stat = os.fstat(fd)
                if (tmp_stat.st_uid, tmp_stat.st_gid) != (preserve.st_uid, preserve.st_gid):
                    os.fchown(fd, preserve.st_uid, preserve.st_gid)
                os.fchmod(fd, preserve.st_mode & 0o777)
            os.fsync(fd)
        os.replace(tmp_path, out_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise
