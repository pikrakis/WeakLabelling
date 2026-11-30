"""Shared cache paths, atomic publication, and non-destructive legacy reuse."""
import errno
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np

DEFAULT_FEATURE_CACHE = Path(__file__).resolve().parents[1] / 'feature_cache'


def atomic_save(path, **arrays):
    """Write numpy data completely before replacing its public cache path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.cache-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as output:
            if path.suffix == '.npy':
                np.save(output, arrays['features'])
            else:
                np.savez(output, **arrays)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def reuse_legacy_features(destination, directories):
    """Import hashed feature files; hard-link on the same filesystem.

    Source files remain in place. Across filesystems, copy atomically instead.
    Existing destination entries are left untouched.
    """
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    linked = copied = 0
    seen = set()
    for directory in directories:
        directory = Path(directory).resolve()
        if directory == destination or directory in seen or not directory.is_dir():
            continue
        seen.add(directory)
        for source in directory.iterdir():
            if not re.fullmatch(r'[0-9a-f]{64}\.npy', source.name) or not source.is_file():
                continue
            target = destination / source.name
            try:
                os.link(source, target)
                linked += 1
            except FileExistsError:
                continue
            except OSError as error:
                if error.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP):
                    raise
                if target.exists():
                    continue
                if copied == 0:
                    print(f'Legacy cache is on another filesystem: copying features into {destination} '
                          '(uses additional disk space).', file=sys.stderr, flush=True)
                fd, temporary = tempfile.mkstemp(prefix='.import-', dir=destination)
                os.close(fd)
                try:
                    shutil.copyfile(source, temporary)
                    try:
                        os.link(temporary, target)
                        copied += 1
                    except FileExistsError:
                        pass
                finally:
                    os.unlink(temporary)
    return dict(linked=linked, copied=copied)


def legacy_cache_directories(run_dir):
    """Find caches in this run and sibling runs, plus standard project outputs."""
    run_dir = Path(run_dir).resolve()
    parents = {run_dir.parent, DEFAULT_FEATURE_CACHE.parent / 'outputs'}
    directories = [run_dir / 'feature_cache', DEFAULT_FEATURE_CACHE]
    for parent in sorted(parents):
        if parent.is_dir():
            directories.extend(sorted(parent.glob('*/feature_cache')))
    return directories
