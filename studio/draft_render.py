"""Mix one fitted professional dub against the Bandit stems on this worker."""
from contextlib import contextmanager, nullcontext, suppress
import asyncio
import hashlib
import math
import re
import json
import secrets
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import sys
import wave
from time import monotonic
import zipfile

from . import draft_source as source

_plan_tasks = {}
_INPUT_CAPS = {'dub_track.wav': 80 * 1024**2, 'nonverbal.wav': 80 * 1024**2, 'summary.json': 4 * 1024**2}
_tasks = {}
_MAX_PENDING = 4
_WARM_STAGES = ('early_provenance', 'early_me', 'early_decode_stereo', 'early_perspective', 'early_stem_power',
                'early_decode_speech', 'early_wpe', 'early_save_wpe', 'early_publish_wpe', 'early_decode_bg',
                'early_bg_power', 'early_decode_mix', 'early_original_lufs', 'early_original_ltas', 'early_publish_final')


class _Progress:
    """A bounded snapshot of this render's stages; no request data is exposed."""
    _mix_stages = {'channel', 'parallel_analyses', 'rooms', 'defects', 'perspective', 'plan_load', 'lines', 'master',
                   'decode', 'reference_track', 'locations', 'wait_wpe', 'wait_me', 'wait_perspective'} | set(_WARM_STAGES)

    def __init__(self):
        self._lock = threading.Lock()
        self._stages = {}
        self._path = None
        self.failure_id = secrets.token_hex(8)
        self.failure_reported = False

    def start(self, name):
        with self._lock:
            self._stages[name] = ('running', monotonic(), None)

    def finish(self, name, state='done'):
        with self._lock:
            _, started, _ = self._stages[name]
            self._stages[name] = (state, started, monotonic())

    def fail_running(self):
        with self._lock:
            self._read_mix()
            now = monotonic()
            for name, (state, started, end) in self._stages.items():
                if state == 'running':
                    self._stages[name] = ('failed', started, now)

    @contextmanager
    def stage(self, name):
        self.start(name)
        try:
            yield
        except BaseException:
            self.finish(name, 'failed')
            raise
        else:
            self.finish(name)

    def _read_mix(self):
        if self._path is None:
            return
        try:
            with self._path.open() as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                        name, state = event['stage'], event['state']
                        started, at = event['started'], event['at']
                        if (name in self._mix_stages and state in ('running', 'done', 'failed') and
                                type(started) in (int, float) and type(at) in (int, float) and
                                0 <= started <= at <= monotonic()):
                            self._stages[name] = (state, started, None if state == 'running' else at)
                    except (ValueError, KeyError, TypeError):
                        continue
        except OSError:
            pass

    def attach(self, path):
        with self._lock:
            self._path = path

    def detach(self):
        with self._lock:
            self._read_mix()
            self._path = None

    def snapshot(self):
        with self._lock:
            self._read_mix()
            now = monotonic()
            return {name: {'state': state, 'elapsed_s': round(max(0, (end or now) - start), 3)}
                    for name, (state, start, end) in self._stages.items()}


def _cpu_budget():
    """Processes the mixer may run: the cgroup CPU quota, not the host's CPU list. 01.12, RunPod: affinity showed 120-128
    host CPUs, the plan forked that many fits on a container quota and its analyses took 142 s instead of 58 s."""
    explicit = os.environ.get('STUDIO_DRAFT_WORKERS')
    if explicit:
        return max(1, int(explicit))
    cpus = len(os.sched_getaffinity(0))
    quota = None
    try:
        limit, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()[:2]
        if limit != 'max':
            quota = int(limit) / int(period)
    except (OSError, ValueError):
        try:
            limit = int(Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read_text())
            period = int(Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read_text())
            if limit > 0 and period > 0:
                quota = limit / period
        except (OSError, ValueError):
            pass
    if quota is not None:
        cpus = min(cpus, max(1, math.ceil(quota)))
    return max(1, cpus)


def _call(script, root, stage, *args, progress=None):
    worker = source._worker
    workers = _cpu_budget()
    env = {**os.environ, 'LAB_DATA': str(root)}
    env.pop('DRAFT_MIX_PROGRESS', None)
    if progress is not None:
        path = root / 'mix-progress.jsonl'
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.close(fd)
        progress.attach(path)
        env['DRAFT_MIX_PROGRESS'] = str(path)
        if stage == 'prepare':
            env['DRAFT_WARM_ATTEMPT'] = progress.failure_id
    try:
        result = subprocess.run([sys.executable, str(script), stage, 'draft', str(root / 'source-cache'),
                                 '--workers', str(workers), *args],
                                env=env, stdout=subprocess.PIPE if stage == 'render' else subprocess.DEVNULL,
                                stderr=None, timeout=1200)
    finally:
        if progress is not None:
            progress.detach()
    if result.returncode:
        raise worker.Fail('mix_failed', f'{stage} failed')
    if stage == 'render':
        return json.loads(result.stdout)['timings']


def _source_layout(root, directory):
    clip = root / 'exp/draft'
    (clip / 'iso').mkdir(parents=True, exist_ok=True)
    for src, dst in (('mix.wav', 'mix.wav'), ('speech.flac', 'bandit_speech.flac'), ('bg.flac', 'bandit_bg.flac')):
        path = clip / dst
        if not path.is_symlink():
            try:
                path.symlink_to(directory / src)
            except FileExistsError:
                if not path.is_symlink() or path.resolve() != (directory / src).resolve():
                    raise
    return clip


def _frames(path, channels):
    with wave.open(str(path), 'rb') as f:
        if (f.getsampwidth(), f.getnchannels(), f.getframerate()) != (2, channels, 44100):
            raise source._worker.Fail('bad_request', 'expected 44.1 kHz PCM16 WAV')
        return f.getnframes()


def _unpack(package, iso):
    with zipfile.ZipFile(package) as bundle:
        entries = bundle.infolist()
        if (len(entries) != len(_INPUT_CAPS) or {entry.filename for entry in entries} != _INPUT_CAPS.keys() or
                any(not 0 < entry.file_size <= _INPUT_CAPS[entry.filename] or
                    entry.flag_bits & 1 or entry.compress_type != zipfile.ZIP_DEFLATED for entry in entries)):
            raise source._worker.Fail('bad_request', 'invalid fitted archive entries')
        for entry in entries:
            with bundle.open(entry) as src, (iso / entry.filename).open('wb') as out:
                shutil.copyfileobj(src, out, 1024 * 1024)


def _run(h, render_id, url, queued_at, progress, mix=None):
    try:
        return _run_impl(h, render_id, url, queued_at, progress, mix)
    except BaseException:
        if render_id is None:
            directory = source._worker.CACHE_DIR / ('draft-' + h)
            if directory.is_dir():
                with suppress(OSError):
                    (directory / 'warm').mkdir(exist_ok=True)
                    (directory / 'warm' / ('warm-failed-' + progress.failure_id)).touch()
        progress.fail_running()
        raise


def _run_impl(h, render_id, url, queued_at, progress, mix=None):
    worker = source._worker
    key = 'draft-' + h
    directory = worker.CACHE_DIR / key
    script = worker.LAB / 'mix_full.py'
    if not script.is_file():
        raise worker.Fail('mix_unsupported', 'worker lab snapshot lacks mix_full.py')
    with worker.using(key), worker._mix_slots.slot(float('inf')):
        progress.finish('queue')
        queue_s = round(monotonic() - queued_at, 3)
        if not (directory / 'prepare.json').is_file():
            raise worker.Fail('draft_missing', 'original stems not on this worker')
        warm_root = directory / 'warm'
        plan_data = directory / 'plan-source/plan/data'
        if render_id is not None and mix == 'lines' and not ((plan_data / 'exp/plan/iso/netflix/plan.json').is_file() and
                                   (directory / 'plan-source/plan/identity').is_file()):
            raise worker.Fail('plan_missing', 'reference mix plan is not ready')
        use_cuda = (os.environ.get('STUDIO_DRAFT_FIT_BACKEND') == 'cuda' or
                    os.environ.get('STUDIO_DRAFT_CANDIDATE_BACKEND') == 'cuda')
        if render_id is None:
            warm_started = monotonic()
            clip = _source_layout(warm_root, directory)
            warm_receipt = warm_root / 'worker-timings.json'
            warm_receipt.unlink(missing_ok=True)
            with worker._gpu if os.environ.get('STUDIO_DRAFT_FIT_BACKEND') == 'cuda' else nullcontext(), progress.stage('warm'):
                _call(script, warm_root, 'prepare', '--frames', str(_frames(clip / 'mix.wav', 2)), progress=progress)
            temporary = warm_root / 'worker-timings.tmp'
            temporary.write_text(json.dumps({'total_s': round(monotonic() - warm_started, 3), 'queue_s': queue_s}))
            temporary.replace(warm_receipt)
            return {'ready': True}
        ready = directory / f'{render_id}.m4a'
        receipt = directory / f'{render_id}.json'
        if not ready.is_file():
            with tempfile.TemporaryDirectory(dir=directory, prefix='fit-') as d:
                folder = Path(d)
                clip = _source_layout(folder, directory)
                (folder / 'source-cache').symlink_to(warm_root / 'source-cache')
                started = monotonic()
                package = folder / 'fitted.zip'
                with progress.stage('input'):
                    source._download(url, package, 165 * 1024**2)
                downloaded = monotonic()
                with progress.stage('unpack'):
                    _unpack(package, clip / 'iso')
                package.unlink()
                input_s = round(downloaded - started, 3)
                unpack_s = round(monotonic() - downloaded, 3)
                summary = json.loads((clip / 'iso/summary.json').read_text())
                if not isinstance(summary.get('report'), list) or not summary['report']:
                    raise worker.Fail('bad_request', 'empty fit report')
                n = _frames(clip / 'iso/dub_track.wav', 1)
                if not 0 < n <= 900 * 44100 or _frames(clip / 'iso/nonverbal.wav', 1) != n:
                    raise worker.Fail('bad_request', 'unaligned fitted tracks')
                started = monotonic()
                progress.start('fit_gpu_wait')
                with worker._gpu if use_cuda else nullcontext():
                    progress.finish('fit_gpu_wait')
                    fit_gpu_wait_s = round(monotonic() - started, 3) if use_cuda else 0.0
                    with progress.stage('mix'):
                        args = ('--plan-data', str(plan_data)) if mix == 'lines' else ()
                        timings = _call(script, folder, 'render', *args, progress=progress)
                timings.update(queue_s=queue_s, input_s=input_s, unpack_s=unpack_s, fit_gpu_wait_s=fit_gpu_wait_s)
                started = monotonic()
                stage = folder / 'mix.m4a'
                with progress.stage('aac'):
                    worker.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(clip / 'iso/mix_netflix.wav'),
                                '-vn', '-c:a', 'aac', '-b:a', '160k', str(stage)], 'mix_failed', 120)
                timings['aac_s'] = round(monotonic() - started, 3)
                receipt.write_text(json.dumps(timings))
                stage.replace(ready)
        return {'ready': True, 'bytes': ready.stat().st_size, 'timings': json.loads(receipt.read_bytes())}


def _build_plan(h, payload, identity, queued=None, cache_failure=None, cache_attempt=None):
    started = monotonic()
    worker = source._worker
    key = 'draft-' + h
    directory = worker.CACHE_DIR / key
    with worker.using(key):
        if not (directory / 'prepare.json').is_file():
            raise worker.Fail('draft_missing', 'original stems not on this worker')
        base = directory / 'plan-source'
        base.mkdir(exist_ok=True)
        use_cuda = (os.environ.get('STUDIO_DRAFT_FIT_BACKEND') == 'cuda' or
                    os.environ.get('STUDIO_DRAFT_CANDIDATE_BACKEND') == 'cuda')
        stems = _source_layout(directory / 'warm', directory).resolve()
        cache = (directory / 'warm/source-cache').resolve()
        workers = _cpu_budget()
        waiting = monotonic()
        with worker._gpu if use_cuda else nullcontext():
            gpu_wait_s = round(monotonic() - waiting, 3) if use_cuda else 0.0
            worker.plan_blocking(base, 'plan', None, payload, workers=workers,
                                 source_cache=cache, prepared_stems=stems, wait_cache=True,
                                 cache_failure=cache_failure, cache_attempt=cache_attempt)
        worker_path = base / 'plan/worker-timings.json'
        try:
            worker_times = json.loads(worker_path.read_text())
        except (OSError, ValueError):
            worker_times = {}
        worker_times['gpu_wait_s'] = gpu_wait_s
        worker_times['executor_wait_s'] = round(started - queued, 3) if queued is not None else 0.0
        worker_times['worker_total_s'] = round(monotonic() - started, 3)
        worker_path.write_text(json.dumps(worker_times))
        marker = base / 'plan/identity'
        temporary = base / 'plan/identity.tmp'
        temporary.write_text(identity)
        temporary.replace(marker)


async def _schedule_plan(h, payload, identity, warm):
    worker = source._worker
    with worker.using('draft-' + h):
        if warm is not None and warm[0].done():
            warm[0].result()
        failure = (worker.CACHE_DIR / ('draft-' + h) / 'warm' / ('warm-failed-' + warm[1].failure_id)) if warm else None
        attempt = warm[1].failure_id if warm else None
        return await asyncio.get_running_loop().run_in_executor(worker._cpu, _build_plan, h, payload, identity,
                                                                monotonic(), failure, attempt)



def _plan_answer(directory):
    def stages(path):
        progress = _Progress()
        progress.attach(path)
        return progress.snapshot()
    warm_path = directory / 'warm/mix-progress.jsonl'
    warm = stages(warm_path)
    try:
        warm_receipt = json.loads((directory / 'warm/worker-timings.json').read_text())
        warm_total = warm_receipt['total_s']
    except (OSError, ValueError, KeyError, TypeError):
        warm_receipt, warm_total = {}, None
    missing_state = ('not_recorded' if not warm_path.is_file() or warm_total is not None or
                     warm.get('early_publish_final', {}).get('state') == 'done' else 'pending')
    for name in _WARM_STAGES:
        warm.setdefault(name, {'state': missing_state, 'elapsed_s': 0})
    plan_dir = directory / 'plan-source/plan'
    try:
        worker = json.loads((plan_dir / 'worker-timings.json').read_text())
    except (OSError, ValueError):
        worker = {}
    return {'ready': True, 'timings': {'warm': warm, 'warm_total_s': warm_total,
                                      'warm_queue_s': warm_receipt.get('queue_s'),
                                      'plan': stages(plan_dir / 'plan-progress.jsonl'), 'worker': worker}}


async def draft_plan(**payload):
    """Build the realtime reference plan for draft stems once, with pollable errors."""
    worker = source._worker
    try:
        h = source._hash(payload)
        rows, voices, samples = (payload.get(name) for name in ('rows', 'voices', 'samples'))
        identity = None
        if any(name in payload for name in ('rows', 'voices', 'samples')):
            if (not isinstance(rows, list) or not rows or len(rows) > 10000 or
                    not isinstance(voices, dict) or not voices or not isinstance(samples, dict) or
                    not all(isinstance(s, str) and isinstance(v, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', v)
                            for s, v in voices.items()) or set(voices.values()) != set(samples) or
                    not all(isinstance(v, str) and len(v) <= 8 * 1024 * 1024 for v in samples.values()) or
                    not all(isinstance(r, dict) and isinstance(r.get('speaker'), str) and r['speaker'] in voices and
                            type(r.get('start')) in (int, float) and type(r.get('end')) in (int, float) and
                            0 <= r['start'] < r['end'] <= 901 for r in rows)):
                raise worker.Fail('bad_request', 'invalid reference plan inputs')
            identity = hashlib.sha256(json.dumps([rows, voices, samples], sort_keys=True,
                                                 separators=(',', ':')).encode()).hexdigest()
        directory = worker.CACHE_DIR / ('draft-' + h)
        with worker.using('draft-' + h):
            if not (directory / 'prepare.json').is_file():
                raise worker.Fail('draft_missing', 'original stems not on this worker')
            marker = directory / 'plan-source/plan/identity'
            if marker.is_file():
                if identity is not None and marker.read_text() != identity:
                    raise worker.Fail('bad_request', 'reference plan inputs changed')
                return _plan_answer(directory)
        job = _plan_tasks.get(h)
        if job is not None:
            old_identity, future = job
            if identity is not None and identity != old_identity:
                raise worker.Fail('bad_request', 'reference plan inputs changed')
            if not future.done():
                return {'pending': True}
            del _plan_tasks[h]
            future.result()
            if not marker.is_file():
                raise worker.Fail('mix_failed', 'reference plan was not published')
            return _plan_answer(directory)
        if identity is None:
            raise worker.Fail('plan_missing', 'reference plan has not been started')
        for old, (_, finished) in list(_plan_tasks.items()):
            if finished.done():
                del _plan_tasks[old]
                finished.exception()
        if len(_plan_tasks) >= _MAX_PENDING:
            raise worker.Fail('busy', 'draft plan queue is full')
        warm = _tasks.get((h, None))
        if warm is None:
            for old, (finished, _) in list(_tasks.items()):
                if finished.done():
                    del _tasks[old]
                    finished.exception()
            if len(_tasks) >= _MAX_PENDING:
                raise worker.Fail('busy', 'draft mixer queue is full')
            progress = _Progress()
            progress.start('queue')
            warm_future = asyncio.get_running_loop().run_in_executor(
                worker._cpu, _run, h, None, None, monotonic(), progress, None)
            warm = _tasks[(h, None)] = (warm_future, progress)
        future = asyncio.create_task(_schedule_plan(h, payload, identity, warm))
        _plan_tasks[h] = (identity, future)
        return {'pending': True}
    except worker.Fail as exc:
        return worker.answer_error(exc)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return worker.answer_error(worker.Fail('mix_failed', 'cannot build reference mix plan'))


async def draft_render(**payload):
    worker = source._worker
    progress = None
    try:
        h = source._hash(payload)
        render_id = payload.get('renderId')
        url = payload.get('fittedUrl')
        mix = payload.get('mix')
        if mix not in (None, 'lines') or (mix is not None and render_id is None):
            raise worker.Fail('bad_request', 'invalid draft mix mode')
        if render_id is not None:
            if not isinstance(render_id, str) or not source._HASH.fullmatch(render_id):
                raise worker.Fail('bad_request', 'invalid render id')
            url = source._url(url)
        elif url is not None or 'files' in payload:
            raise worker.Fail('bad_request', 'fitted inputs require render id')
        key = (h, render_id)
        if render_id is not None:
            warm = _tasks.get((h, None))
            if warm is not None:
                future, progress = warm
                if not future.done():
                    return {'pending': True, 'progress': progress.snapshot()}
                # Give transports that raise on error one poll with the failed stage.
                if future.exception() is not None and not progress.failure_reported:
                    progress.failure_reported = True
                    return {'pending': True, 'progress': progress.snapshot()}
                del _tasks[(h, None)]
                future.result()
        job = _tasks.get(key)
        if job is not None:
            future, progress = job
            if not future.done():
                return {'pending': True, 'progress': progress.snapshot()}
            if future.exception() is not None and not progress.failure_reported:
                progress.failure_reported = True
                return {'pending': True, 'progress': progress.snapshot()}
            del _tasks[key]
            return {**future.result(), 'progress': progress.snapshot()}
        # A fast repeat can arrive after the first response was lost.
        with worker.using('draft-' + h):
            directory = worker.CACHE_DIR / ('draft-' + h)
            if not (directory / 'prepare.json').is_file():
                raise worker.Fail('draft_missing', 'original stems not on this worker')
            if render_id is not None and (directory / f'{render_id}.m4a').is_file():
                return {'ready': True, 'bytes': (directory / f'{render_id}.m4a').stat().st_size,
                        'timings': json.loads((directory / f'{render_id}.json').read_bytes())}
        for old, (future, _) in list(_tasks.items()):
            if future.done():
                del _tasks[old]
                future.exception()
        if len(_tasks) >= _MAX_PENDING:
            raise worker.Fail('busy', 'draft mixer queue is full')
        progress = _Progress()
        progress.start('queue')
        queued_at = monotonic()
        future = asyncio.get_running_loop().run_in_executor(worker._cpu, _run, h, render_id, url, queued_at, progress, mix)
        _tasks[key] = (future, progress)
        return {'pending': True, 'progress': progress.snapshot()}
    except worker.Fail as exc:
        result = worker.answer_error(exc)
        if progress is not None:
            result['progress'] = progress.snapshot()
        return result
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, AttributeError, wave.Error, zipfile.BadZipFile):
        result = worker.answer_error(worker.Fail('mix_failed', 'cannot render fitted inputs'))
        if progress is not None:
            result['progress'] = progress.snapshot()
        return result
