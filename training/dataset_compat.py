"""Process-only classifier repair for the preserved, pinned datasets stack.

No installed package or dependency version is changed. The classifier follows
the LocalFileSystem type check in upstream datasets, retaining legacy None=False.
https://github.com/huggingface/datasets/blob/main/src/datasets/filesystems/__init__.py
"""
import hashlib
import importlib.metadata
import inspect
from pathlib import Path
import sys


def install():
    versions = {n: importlib.metadata.version(n) for n in ('datasets', 'fsspec', 'pyarrow')}
    if versions != {'datasets': '2.14.4', 'fsspec': '2026.9.0', 'pyarrow': '20.0.0'}:
        raise RuntimeError('Unadmitted dataset compatibility stack: ' + str(versions))
    import datasets.filesystems as filesystems
    from fsspec.implementations.local import LocalFileSystem
    existing = getattr(filesystems, '_operator_local_fs_classifier_repair', None)
    if existing is not None:
        return existing
    original = filesystems.is_remote_filesystem
    source = inspect.getsource(original)
    if 'fs.protocol != "file"' not in source or not original(LocalFileSystem()):
        raise RuntimeError('Expected preserved legacy classifier and actual tuple-protocol mismatch')
    source_file = Path(inspect.getsourcefile(original)).resolve()
    original_file_sha = hashlib.sha256(source_file.read_bytes()).hexdigest()

    def is_remote_filesystem(fs):
        return fs is not None and not isinstance(fs, LocalFileSystem)

    patched = []
    for name, module in tuple(sys.modules.items()):
        if name == 'datasets' or name.startswith('datasets.'):
            if getattr(module, 'is_remote_filesystem', None) is original:
                module.is_remote_filesystem = is_remote_filesystem
                patched.append(name)
    assert filesystems.is_remote_filesystem(LocalFileSystem()) is False
    assert hashlib.sha256(source_file.read_bytes()).hexdigest() == original_file_sha
    record = {'versions': versions, 'local_protocol': LocalFileSystem().protocol,
              'local_misclassified_before': True, 'local_is_remote_after': False,
              'patched_module_aliases': patched, 'installed_source': str(source_file),
              'installed_source_SHA256_unchanged': original_file_sha,
              'package_versions_or_files_changed': False,
              'Ray_worker_propagation_or_training_accepted': False}
    filesystems._operator_local_fs_classifier_repair = record
    return record


