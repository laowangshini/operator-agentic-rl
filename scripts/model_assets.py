"""Download verified tutorial model files from the domestic mirror."""
import hashlib
from functools import lru_cache
import http.client
import json
import shutil
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener


def fingerprint(path):
    stat = path.stat()
    return (str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=4096)
def _digest(key):
    path = Path(key[0])
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    if fingerprint(path) != key:
        raise ValueError(f'校验期间文件发生变化，请停止其他写入后重试：{path}')
    return value.hexdigest()


def digest(path):
    # Reuse a hash only within this process while the file identity and metadata stay unchanged.
    return _digest(fingerprint(Path(path)))


def download_base_modelscope(spec, output):
    """Use an official mirror verified against the tutorial's fixed base weights."""
    mirrors = json.loads(Path(__file__).with_name('base_model_mirrors.json').read_text(encoding='utf-8'))
    mirror = mirrors[spec['repo']]
    if mirror['source_revision'] != spec['revision']:
        raise ValueError('底模版本与国内镜像清单不一致，请核对代码版本。')
    download_modelscope(spec['repo'], mirror['files'], output, revision=mirror['revision'])


def file_url(repo, name, revision, repo_type):
    if repo_type not in ('model', 'dataset'):
        raise ValueError('Unsupported ModelScope repository type')
    return f'https://modelscope.cn/api/v1/{repo_type}s/{repo}/repo?' + urlencode(
        {'Revision': revision, 'FilePath': name})


def require_space(directory, needed):
    """Check the actual filesystem, including a not-yet-created output path."""
    existing = Path(directory).resolve()
    while not existing.exists():
        existing = existing.parent
    free = shutil.disk_usage(existing).free
    if free < needed:
        raise ValueError(f'{directory} 所在磁盘空间不足：可用 {free / 1024**3:.2f} GiB，'
                         f'本步骤需要 {needed / 1024**3:.2f} GiB。请腾出空间或设置 HOW_AGENTIC_DATA。')
    return free


def remote_size(opener, url):
    # HEAD avoids mirrors that return status 200 with a one-byte Range response.
    for attempt in range(3):
        try:
            with opener.open(Request(url, method='HEAD'), timeout=120) as response:
                size = (response.headers['Content-Range'].rsplit('/', 1)[-1]
                        if response.headers.get('Content-Range') else response.headers.get('Content-Length', ''))
                if not size.isdigit():
                    raise ValueError('下载服务未提供文件大小，无法提前检查空间，请稍后重试。')
                return int(size)
        except (URLError, OSError, http.client.IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(2)


def plan_modelscope(repo, files, output, revision='v2026.12.03', repo_type='model', remote_paths=None, sizes=None):
    root = Path(output).resolve()
    opener = build_opener(ProxyHandler({}))
    rows = []
    for name, expected in files.items():
        target = (root / name).resolve()
        if not target.is_relative_to(root):
            raise ValueError('Model file must remain inside the output directory')
        if target.is_file() and target.stat().st_size >= 64 * 1024**2:
            print(f'校验已有文件：{name}（{target.stat().st_size / 1024**3:.2f} GiB）', flush=True)
        valid = target.is_file() and digest(target) == expected
        size = (target.stat().st_size if valid else (sizes or {}).get(name))
        if size is None:
            size = remote_size(opener, file_url(repo, (remote_paths or {}).get(name, name), revision, repo_type))
        if not isinstance(size, int) or size < 0:
            raise ValueError(f'无效的文件大小：{name}')
        # Budget a complete .part even when partial bytes exist: servers may ignore Range.
        rows.append({'path': name, 'bytes': size, 'valid': valid})
    return rows


def download_modelscope(repo, files, output, revision='v2026.12.03', repo_type='model', remote_paths=None, sizes=None):
    """Use the same SHA-256 values as the Hugging Face release; resume partial files."""
    root = Path(output).resolve()
    if repo_type not in ('model', 'dataset'):
        raise ValueError('Unsupported ModelScope repository type')
    # Domestic downloads bypass environment and Windows system proxies.
    opener = build_opener(ProxyHandler({}))
    planned = plan_modelscope(repo, files, output, revision, repo_type, remote_paths, sizes)
    require_space(root, sum(row['bytes'] for row in planned if not row['valid']) + 1024**3)
    lengths = {row['path']: row['bytes'] for row in planned}
    for name, expected in files.items():
        target = (root / name).resolve()
        if not target.is_relative_to(root):
            raise ValueError('Model file must remain inside the output directory')
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and digest(target) == expected:
            print(f'已校验：{name}', flush=True)
            continue
        part = target.with_name(target.name + '.part')
        remote_name = (remote_paths or {}).get(name, name)
        url = file_url(repo, remote_name, revision, repo_type)
        for attempt in range(3):
            if part.is_file() and digest(part) == expected:
                break
            offset = part.stat().st_size if part.exists() else 0
            if lengths[name] >= 64 * 1024**2:
                print(f'下载 {name}：{offset / 1024**3:.2f} / {lengths[name] / 1024**3:.2f} GiB', flush=True)
            headers = {'Range': f'bytes={offset}-'} if offset else {}
            # Recheck immediately before downloading in case another process used disk space.
            require_space(root, lengths[name] + 1024**3)
            try:
                with opener.open(Request(url, headers=headers), timeout=120) as response:
                    content_range = response.headers.get('Content-Range', '')
                    partial = response.status == 206 or bool(content_range)
                    append = offset > 0 and partial
                    if partial and not content_range.startswith(f'bytes {offset}-'):
                        raise RuntimeError('Server returned an unexpected resume offset')
                    with part.open('ab' if append else 'wb') as stream:
                        received = offset if append else 0
                        reported = time.monotonic()
                        for block in iter(lambda: response.read(1024 * 1024), b''):
                            stream.write(block)
                            received += len(block)
                            if time.monotonic() - reported >= 30:
                                print(f'下载 {name}：{received / 1024**3:.2f} / {lengths[name] / 1024**3:.2f} GiB', flush=True)
                                reported = time.monotonic()
                if digest(part) != expected:
                    # Only discard this downloader's incomplete temporary file.
                    part.unlink()
                    raise RuntimeError(f'Model file checksum mismatch: {name}')
                break
            except (URLError, TimeoutError, OSError, http.client.IncompleteRead, RuntimeError) as error:
                if isinstance(error, HTTPError) and error.code == 416 and part.exists():
                    part.unlink()
                if attempt == 2:
                    raise
                print(f'下载中断，正在继续：{name}', flush=True)
                time.sleep(2)
        part.replace(target)
        print(f'已下载并校验：{name}', flush=True)
