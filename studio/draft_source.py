"""Opt-in, worker-local lossless stems for the draft dubbing pipeline."""
import asyncio
import base64
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from urllib.parse import urlsplit

import requests


_MAX_BYTES = 200 * 1024 * 1024
_MAX_MS = 15 * 60 * 1000
_MAX_READ = 4 * 1024 * 1024
_MAX_JOBS = 8
_HASH = re.compile(r'[0-9a-f]{32}\Z')
_PATH = re.compile(r'/studio/internal/audio/[0-9a-f]{32}\Z')
_QUERY = re.compile(r'exp=[0-9]{1,20}&sig=[0-9a-f]{64}\Z')
_jobs = {}
_assemblies = {}
_worker = None
_origin = None


def configure(worker):
    """Enable the routes only for a strictly configured HTTPS origin; fail closed on bad configuration."""
    global _worker, _origin
    origin = os.environ.get('STUDIO_DRAFT_ORIGIN', '')
    if not origin:
        return False
    try:
        parsed = urlsplit(origin)
        valid = (parsed.scheme == 'https' and parsed.hostname and parsed.username is None and
                 parsed.password is None and parsed.port != 0 and not parsed.path and
                 not parsed.query and not parsed.fragment and origin == 'https://' + parsed.netloc and
                 re.fullmatch(r'[A-Za-z0-9.\-\[\]:]+', parsed.netloc))
    except ValueError:
        valid = False
    if not valid:
        raise ValueError('STUDIO_DRAFT_ORIGIN must be an HTTPS origin without a path')
    required = os.environ.get('STUDIO_DRAFT_CUDA_REQUIRED') == '1'
    backend = os.environ.setdefault('STUDIO_DRAFT_FIT_BACKEND', 'cuda' if required else 'cpu')
    if backend not in ('cuda', 'cpu') or (required and backend != 'cuda'):
        raise ValueError('invalid draft mixer backend for this worker image')
    if backend == 'cuda':
        import cupy
        if cupy.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError('draft CUDA mixer requires a visible NVIDIA GPU')
    _worker, _origin = worker, origin
    return True


def _hash(p):
    h = p.get('audioHash')
    if not isinstance(h, str) or not _HASH.fullmatch(h):
        raise _worker.Fail('bad_request', 'invalid audioHash')
    return h


def _url(value):
    if not isinstance(value, str) or len(value) > 2048:
        raise _worker.Fail('bad_request', 'invalid audioUrl')
    try:
        parsed = urlsplit(value)
        valid = (value.startswith(_origin + '/') and parsed.scheme == 'https' and
                 'https://' + parsed.netloc == _origin and not parsed.fragment and
                 _PATH.fullmatch(parsed.path) and _QUERY.fullmatch(parsed.query))
    except ValueError:
        valid = False
    if not valid:
        raise _worker.Fail('bad_request', 'invalid audioUrl')
    return value


def _download(url, path, max_bytes=_MAX_BYTES):
    deadline = time.monotonic() + _worker.DOWNLOAD_TIMEOUT_S
    try:
        with requests.get(url, stream=True, allow_redirects=False, timeout=(10, 30),
                          headers={'Accept-Encoding': 'identity'}) as response:
            if response.status_code != 200 or response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
                raise _worker.Fail('download_failed', 'source request failed')
            length = response.headers.get('Content-Length')
            if length is not None and (not length.isdigit() or int(length) > max_bytes):
                raise _worker.Fail('too_large', 'input exceeds draft limit')
            count = 0
            with path.open('wb') as out:
                for chunk in response.iter_content(1024 * 1024):
                    if time.monotonic() > deadline:
                        raise _worker.Fail('download_failed', 'source request timed out')
                    count += len(chunk)
                    if count > max_bytes:
                        raise _worker.Fail('too_large', 'input exceeds draft limit')
                    out.write(chunk)
    except _worker.Fail:
        raise
    except (requests.RequestException, OSError):
        raise _worker.Fail('download_failed', 'source request failed') from None


def _answer(h, directory):
    meta = json.loads((directory / 'prepare.json').read_text())
    return {'audioHash': h, 'durationMs': meta['durationMs'],
            'bytes': {name: (directory / (name + '.flac')).stat().st_size for name in meta['sha256']},
            'timings': meta['timings'], 'sha256': meta['sha256'],
            **({'part': meta['part']} if 'part' in meta else {})}


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def workload(p):
    duration = p.get('durationMs')
    if type(duration) in (int, float) and 0 < duration <= _MAX_MS and math.isfinite(duration):
        return max(1, duration / 1000)
    return 1


def _asr_stem(directory):
    result = subprocess.run(
        ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(directory / 'speech.flac'),
         '-ac', '1', '-ar', '16000', '-c:a', 'flac', '-sample_fmt', 's16', str(directory / 'speech_asr.flac')],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=_worker.DOWNLOAD_TIMEOUT_S)
    if result.returncode:
        raise _worker.Fail('prepare_failed', 'ASR stem conversion failed')


def _prepare(url, h, part=None, asr=False):
    key = 'draft-' + h
    final = _worker.CACHE_DIR / key
    tmp = _worker.CACHE_DIR / (key + '.tmp')
    with _worker._prepare_slot, _worker.using(key):
        if (final / 'prepare.json').is_file():
            return _answer(h, final)
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        start = time.monotonic()
        timings = {}
        try:
            source = tmp / 'source'
            _download(url, source)
            timings['download_s'] = round(time.monotonic() - start, 2)
            decode_start = time.monotonic()
            # Seekable MP4 works even with the index at EOF. Only self-contained
            # media demuxers are allowed, with no nested network protocols.
            result = subprocess.run(
                ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-protocol_whitelist', 'file',
                 '-format_whitelist', 'mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,ogg,mp3,wav,aac,flac,mpegts',
                 '-i', str(source), '-t', '901', '-vn', '-ac', '2', '-ar', '48000',
                 '-c:a', 'flac', str(tmp / 'mix.flac'),
                 '-t', '901', '-vn', '-ac', '2', '-ar', '44100', '-c:a', 'pcm_s16le',
                 str(tmp / 'mix.wav')], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=_worker.DOWNLOAD_TIMEOUT_S)
            if result.returncode:
                raise _worker.Fail('download_failed', 'audio decode failed')
            source.unlink()
            import soundfile as sf
            info = sf.info(str(tmp / 'mix.flac'))
            if info.frames <= 0 or info.frames > 900 * info.samplerate:
                raise _worker.Fail('too_long', 'audio must be between zero and 15 minutes')
            dur = _worker.duration_ms(tmp / 'mix.flac')
            timings['decode_s'] = round(time.monotonic() - decode_start, 2)
            _worker.evict(keep=key)
            wait = time.monotonic()
            with _worker._gpu:
                from . import sep
                timings['gpu_wait_s'] = round(time.monotonic() - wait, 2)
                start_sep = time.monotonic()
                if part is None:
                    sep.separate_file(tmp / 'mix.flac', tmp, _worker._sep)
                else:
                    import numpy as np
                    x, _ = sf.read(str(tmp / 'mix.flac'), dtype='float32', always_2d=True)
                    x = np.ascontiguousarray(x.T)
                    begin, end, speech = sep.separate_part(x, _worker._sep, part['index'], part['count'])
                    for name, samples in (('speech', speech), ('bg', x[:, begin:end] - speech)):
                        sf.write(str(tmp / (name + '.flac')), np.clip(samples.T, -1, 1), sep.FS, subtype='PCM_24')
                    part = {**part, 'start': begin, 'end': end, 'total': x.shape[1]}
            timings['separate_s'] = round(time.monotonic() - start_sep, 2)
            (tmp / 'mix.flac').unlink()
            if asr and part is None:
                _asr_stem(tmp)
            names = ('speech', 'bg', 'speech_asr') if asr and part is None else ('speech', 'bg')
            stems = {name: _sha256(tmp / (name + '.flac')) for name in names}
            timings['total_s'] = round(time.monotonic() - start, 2)
            (tmp / 'prepare.json').write_text(json.dumps({'durationMs': dur, 'timings': timings, 'sha256': stems,
                                                         **({'part': part} if part is not None else {})}))
            if final.exists():
                shutil.rmtree(final)
            tmp.rename(final)
            return _answer(h, final)
        except _worker.Fail:
            raise
        except Exception:
            raise _worker.Fail('prepare_failed', 'source preparation failed') from None
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


async def draft_prepare(**p):
    try:
        h = _hash(p)
        url = _url(p.get('audioUrl'))
        duration = p.get('durationMs')
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not 0 < duration <= _MAX_MS or not math.isfinite(duration):
            raise _worker.Fail('bad_request', 'invalid durationMs')
        part = p.get('part')
        if part is not None and (not isinstance(part, dict) or set(part) != {'index', 'count'} or
                                 type(part['index']) is not int or type(part['count']) is not int or
                                 not 2 <= part['count'] <= 3 or not 0 <= part['index'] < part['count']):
            raise _worker.Fail('bad_request', 'invalid part')
        asr = p.get('asr', False)
        if type(asr) is not bool:
            raise _worker.Fail('bad_request', 'invalid asr')
        key = 'draft-' + h
        with _worker.using(key):
            final = _worker.CACHE_DIR / key
            if (final / 'prepare.json').is_file():
                _jobs.pop(h, None)
                return _answer(h, final)
        job = _jobs.get(h)
        if job is not None and job.done():
            _jobs.pop(h, None)
            return job.result()
        if job is None:
            if len(_jobs) >= _MAX_JOBS:
                for old, future in list(_jobs.items()):
                    if future.done():
                        _jobs.pop(old, None)
                        if len(_jobs) < _MAX_JOBS:
                            break
            if len(_jobs) >= _MAX_JOBS:
                raise _worker.Fail('busy', 'draft preparation queue is full')
            _jobs[h] = asyncio.get_running_loop().run_in_executor(_worker._cpu, _prepare, url, h, part, asr)
        return {'audioHash': h, 'pending': True}
    except _worker.Fail as e:
        return _worker.answer_error(e)

def _assemble(h, parts, asr):
    import soundfile as sf
    key = 'draft-' + h
    directory = _worker.CACHE_DIR / key
    with _worker._prepare_slot, _worker.using(key):
        meta = json.loads((directory / 'prepare.json').read_text())
        own = meta.get('part')
        if own is None:
            return _answer(h, directory)
        if own['index'] != 0 or own['count'] != len(parts) + 1:
            raise _worker.Fail('bad_request', 'invalid home partition')
        temporary = _worker.CACHE_DIR / (key + '.assemble')
        backup = _worker.CACHE_DIR / (key + '.assembly-backup')
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir()
        try:
            descriptors = [own] + [p['part'] for p in parts]
            expected = 0
            for index, part in enumerate(descriptors):
                if (part.get('index') != index or part.get('count') != len(descriptors) or
                        part.get('total') != own['total'] or part.get('start') != expected or
                        type(part.get('end')) is not int or not expected < part['end'] <= own['total']):
                    raise _worker.Fail('bad_request', 'unaligned partitions')
                expected = part['end']
            if expected != own['total']:
                raise _worker.Fail('bad_request', 'incomplete partitions')
            for index, part in enumerate(parts, 1):
                for name in ('speech', 'bg'):
                    path = temporary / f'{index}-{name}.flac'
                    _download(part[name]['url'], path, _MAX_BYTES)
                    if _sha256(path) != part[name]['sha256']:
                        raise _worker.Fail('bad_request', 'partition fingerprint mismatch')
            for name in ('speech', 'bg'):
                target = temporary / (name + '.flac')
                with sf.SoundFile(str(target), 'w', samplerate=48000, channels=2,
                                  format='FLAC', subtype='PCM_24') as out:
                    for index, part in enumerate(descriptors):
                        path = directory / (name + '.flac') if index == 0 else temporary / f'{index}-{name}.flac'
                        with sf.SoundFile(str(path)) as src:
                            if (src.samplerate, src.channels, src.frames, src.subtype) != (
                                    48000, 2, part['end'] - part['start'], 'PCM_24'):
                                raise _worker.Fail('bad_request', 'invalid partition audio')
                            while len(block := src.read(65536, dtype='int32', always_2d=True)):
                                out.write(block)
            if asr:
                _asr_stem(temporary)
            names = ('speech', 'bg', 'speech_asr') if asr else ('speech', 'bg')
            meta['sha256'] = {name: _sha256(temporary / (name + '.flac')) for name in names}
            for index in range(1, len(descriptors)):
                for name in ('speech', 'bg'):
                    (temporary / f'{index}-{name}.flac').unlink()
            meta.pop('part')
            os.link(directory / 'mix.wav', temporary / 'mix.wav')
            (temporary / 'prepare.json').write_text(json.dumps(meta))
            # Never expose a partially concatenated pair of stems as prepared.
            shutil.rmtree(backup, ignore_errors=True)
            directory.rename(backup)
            try:
                temporary.rename(directory)
            except BaseException:
                backup.rename(directory)
                raise
            shutil.rmtree(backup, ignore_errors=True)
            return _answer(h, directory)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)


async def draft_assemble(**p):
    try:
        h = _hash(p)
        parts = p.get('parts')
        asr = p.get('asr', False)
        if not isinstance(parts, list) or not 1 <= len(parts) <= 2 or type(asr) is not bool:
            raise _worker.Fail('bad_request', 'invalid assembly')
        for part in parts:
            if not isinstance(part, dict) or set(part) != {'part', 'speech', 'bg'} or not isinstance(part['part'], dict):
                raise _worker.Fail('bad_request', 'invalid partition')
            for name in ('speech', 'bg'):
                asset = part[name]
                if (not isinstance(asset, dict) or set(asset) != {'url', 'sha256'} or
                        not isinstance(asset['sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', asset['sha256'])):
                    raise _worker.Fail('bad_request', 'invalid partition asset')
                _url(asset['url'])
        job = _assemblies.get(h)
        if job is not None and job.done():
            _assemblies.pop(h, None)
            return job.result()
        if job is None:
            if len(_assemblies) >= _MAX_JOBS:
                raise _worker.Fail('busy', 'draft assembly queue is full')
            _assemblies[h] = asyncio.get_running_loop().run_in_executor(_worker._cpu, _assemble, h, parts, asr)
        return {'audioHash': h, 'pending': True}
    except _worker.Fail as e:
        return _worker.answer_error(e)



def _read(h, filename, offset, size):
    key = 'draft-' + h
    with _worker.using(key):
        path = _worker.CACHE_DIR / key / filename
        try:
            with path.open('rb') as stream:
                total = os.fstat(stream.fileno()).st_size
                stream.seek(offset)
                data = stream.read(size)
        except FileNotFoundError:
            return {'error': 'draft_missing'}
        return {'data': base64.b64encode(data).decode('ascii'), 'offset': offset, 'size': len(data), 'total': total}


async def draft_read(**p):
    try:
        h = _hash(p)
        artifact, offset, size = p.get('artifact'), p.get('offset'), p.get('size')
        if (artifact not in ('speech', 'bg', 'speech_asr', 'mix') or type(offset) is not int or offset < 0 or offset > (1 << 63) - 1 or
                type(size) is not int or not 0 < size <= _MAX_READ):
            raise _worker.Fail('bad_request', 'invalid artifact, offset or size')
        if artifact == 'mix':
            render_id = p.get('renderId')
            if not isinstance(render_id, str) or not _HASH.fullmatch(render_id):
                raise _worker.Fail('bad_request', 'invalid render id')
            name = render_id + '.m4a'
        else:
            name = artifact + '.flac'
        return await asyncio.get_running_loop().run_in_executor(_worker._cpu, _read, h, name, offset, size)
    except _worker.Fail as e:
        return _worker.answer_error(e)
