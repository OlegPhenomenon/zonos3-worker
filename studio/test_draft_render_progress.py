"""Offline tests of the isolated draft render progress protocol."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

from studio import draft_render, draft_source


class Fail(Exception):
    def __init__(self, code, detail):
        self.code, self.detail = code, detail


class RenderProgressTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.hash = 'a' * 32
        self.render_id = 'b' * 32
        self.url = 'https://example.test/studio/internal/audio/' + 'c' * 32 + '?exp=123&sig=' + 'd' * 64
        self.payload = {'audioHash': self.hash, 'renderId': self.render_id, 'fittedUrl': self.url}
        worker = types.SimpleNamespace(
            Fail=Fail, CACHE_DIR=self.root, using=lambda key: nullcontext(),
            answer_error=lambda exc: {'error': exc.code, 'detail': exc.detail})
        self.worker_patch = patch.object(draft_source, '_worker', worker)
        self.origin_patch = patch.object(draft_source, '_origin', 'https://example.test')
        self.worker_patch.start()
        self.origin_patch.start()
        self.addCleanup(self.worker_patch.stop)
        self.addCleanup(self.origin_patch.stop)
        self.addCleanup(draft_render._plan_tasks.clear)
        self.addCleanup(draft_render._tasks.clear)

    async def test_poll_reports_live_and_completed_stages(self):
        progress = draft_render._Progress()
        progress.start('queue')
        future = asyncio.get_running_loop().create_future()
        draft_render._tasks[(self.hash, self.render_id)] = (future, progress)
        first = await draft_render.draft_render(**self.payload)
        self.assertTrue(first['pending'])
        self.assertEqual(first['progress']['queue']['state'], 'running')
        progress.finish('queue')
        progress.start('input')
        second = await draft_render.draft_render(**self.payload)
        self.assertEqual(second['progress']['queue']['state'], 'done')
        self.assertEqual(second['progress']['input']['state'], 'running')
        progress.finish('input')
        future.set_result({'ready': True, 'bytes': 17, 'timings': {}})
        last = await draft_render.draft_render(**self.payload)
        self.assertTrue(last['ready'])
        self.assertEqual(last['progress']['input']['state'], 'done')

    async def test_warm_wait_and_failed_render_remain_visible(self):
        progress = draft_render._Progress()
        progress.start('warm')
        future = asyncio.get_running_loop().create_future()
        draft_render._tasks[(self.hash, None)] = (future, progress)
        waiting = await draft_render.draft_render(**self.payload)
        self.assertEqual(waiting['progress']['warm']['state'], 'running')
        progress.fail_running()
        future.set_exception(Fail('mix_failed', 'safe failure'))
        notification = await draft_render.draft_render(**self.payload)
        self.assertTrue(notification['pending'])
        self.assertEqual(notification['progress']['warm']['state'], 'failed')
        failed = await draft_render.draft_render(**self.payload)
        self.assertEqual(failed['error'], 'mix_failed')
        self.assertEqual(failed['progress']['warm']['state'], 'failed')
        self.assertNotIn(self.url, json.dumps(failed))

    async def test_render_failure_is_visible_before_terminal_error(self):
        progress = draft_render._Progress()
        progress.start('aac')
        progress.fail_running()
        future = asyncio.get_running_loop().create_future()
        future.set_exception(Fail('mix_failed', 'safe failure'))
        draft_render._tasks[(self.hash, self.render_id)] = (future, progress)
        first = await draft_render.draft_render(**self.payload)
        self.assertTrue(first['pending'])
        self.assertEqual(first['progress']['aac']['state'], 'failed')
        second = await draft_render.draft_render(**self.payload)
        self.assertEqual(second['error'], 'mix_failed')

    async def test_mix_file_parallel_stages_and_failure(self):
        path = self.root / 'events'
        path.touch()
        progress = draft_render._Progress()
        progress.attach(path)
        now = draft_render.monotonic()
        events = [
            {'stage': 'rooms', 'state': 'running', 'started': now, 'at': now},
            {'stage': 'defects', 'state': 'running', 'started': now, 'at': now},
            {'stage': 'defects', 'state': 'done', 'started': now, 'at': now},
            {'stage': 'secret-url', 'state': 'done', 'started': now, 'at': now},
        ]
        path.write_text(''.join(json.dumps(event) + '\n' for event in events) + '{partial')
        snapshot = progress.snapshot()
        self.assertEqual(snapshot['rooms']['state'], 'running')
        self.assertEqual(snapshot['defects']['state'], 'done')
        self.assertNotIn('secret-url', snapshot)
        progress.detach()
        progress.fail_running()
        self.assertEqual(progress.snapshot()['rooms']['state'], 'failed')

    async def test_queue_failure_is_marked_failed(self):
        progress = draft_render._Progress()
        progress.start('queue')
        with patch.object(draft_render, '_run_impl', side_effect=Fail('bad', 'bad')):
            with self.assertRaises(Fail):
                draft_render._run(self.hash, self.render_id, self.url, draft_render.monotonic(), progress)
        self.assertEqual(progress.snapshot()['queue']['state'], 'failed')

    async def test_warm_failure_publishes_attempt_specific_marker(self):
        directory = self.root / ('draft-' + self.hash)
        directory.mkdir()
        progress = draft_render._Progress()
        progress.start('queue')
        with patch.object(draft_render, '_run_impl', side_effect=Fail('mix_failed', 'warm failed')):
            with self.assertRaises(Fail):
                draft_render._run(self.hash, None, None, draft_render.monotonic(), progress)
        self.assertTrue((directory / 'warm' / ('warm-failed-' + progress.failure_id)).is_file())

    async def test_reference_plan_polls_same_future_and_rejects_changed_inputs(self):
        directory = self.root / ('draft-' + self.hash)
        directory.mkdir()
        (directory / 'prepare.json').touch()
        cache = directory / 'warm/source-cache'
        cache.mkdir(parents=True)
        (cache / 'source.json').write_text(json.dumps({'artifacts': {name: {} for name in
            ('wpe.npy', 'me.npz', 'perspective.npz', 'stem_power.npy', 'bg_power.npy', 'original_ltas.npy')}}))
        payload = {'audioHash': self.hash, 'rows': [{'start': 0, 'end': 1, 'speaker': 'a'}],
                   'voices': {'a': 'Kore'}, 'samples': {'Kore': 'd2F2'}}
        future = asyncio.get_running_loop().create_future()
        warm = asyncio.get_running_loop().create_future()
        warm.set_result({'ready': True})
        draft_render._tasks[(self.hash, None)] = (warm, draft_render._Progress())
        self.worker_patch.stop()
        worker = types.SimpleNamespace(Fail=Fail, CACHE_DIR=self.root, _cpu=None,
                                       using=lambda key: nullcontext(),
                                       answer_error=lambda exc: {'error': exc.code, 'detail': exc.detail})
        with patch.object(draft_source, '_worker', worker):
            with patch.object(asyncio.get_running_loop(), 'run_in_executor', return_value=future) as submit:
                self.assertTrue((await draft_render.draft_plan(**payload))['pending'])
                await asyncio.sleep(0)
                self.assertTrue((await draft_render.draft_plan(audioHash=self.hash))['pending'])
                changed = dict(payload, rows=[{'start': 0, 'end': 2, 'speaker': 'a'}])
                self.assertEqual((await draft_render.draft_plan(**changed))['error'], 'bad_request')
                self.assertEqual(submit.call_count, 1)
                marker = directory / 'plan-source/plan'
                marker.mkdir(parents=True)
                (marker / 'identity').write_text(draft_render._plan_tasks[self.hash][0])
                now = draft_render.monotonic()
                event = lambda stage: json.dumps({'stage': stage, 'state': 'done', 'started': now - 1, 'at': now}) + '\n'
                (directory / 'warm/mix-progress.jsonl').write_text(event('early_wpe') + event('early_me'))
                (marker / 'plan-progress.jsonl').write_text(event('decode') + event('reference_track') +
                                                           event('channel') + event('rooms') +
                                                           event('defects') + event('perspective') + event('locations'))
                (marker / 'worker-timings.json').write_text(json.dumps({'setup_s': 1.0, 'total_s': 2.0}))
                future.set_result(None)
                await draft_render._plan_tasks[self.hash][1]
                ready = await draft_render.draft_plan(audioHash=self.hash)
                self.assertTrue(ready['ready'])
                self.assertEqual(ready['timings']['warm']['early_wpe']['elapsed_s'], 1.0)
                self.assertEqual(ready['timings']['warm']['early_me']['elapsed_s'], 1.0)
                self.assertIsNone(ready['timings']['warm_total_s'])
                self.assertEqual(ready['timings']['warm']['early_bg_power']['state'], 'pending')
                for stage in ('decode', 'reference_track', 'channel', 'rooms', 'defects', 'perspective', 'locations'):
                    self.assertEqual(ready['timings']['plan'][stage]['elapsed_s'], 1.0)
                self.assertEqual(ready['timings']['worker']['setup_s'], 1.0)
                (directory / 'warm/worker-timings.json').write_text(json.dumps({'total_s': 42.0}))
                later = await draft_render.draft_plan(audioHash=self.hash)
                self.assertTrue(later['ready'])
                self.assertEqual(later['timings']['warm_total_s'], 42.0)
                self.assertEqual(later['timings']['warm']['early_bg_power']['state'], 'not_recorded')

    async def test_reference_plan_failure_is_not_reported_ready(self):
        directory = self.root / ('draft-' + self.hash)
        directory.mkdir()
        (directory / 'prepare.json').touch()
        payload = {'audioHash': self.hash, 'rows': [{'start': 0, 'end': 1, 'speaker': 'a'}],
                   'voices': {'a': 'Kore'}, 'samples': {'Kore': 'd2F2'}}
        future = asyncio.get_running_loop().create_future()
        import hashlib
        identity = hashlib.sha256(json.dumps([payload['rows'], payload['voices'], payload['samples']],
                                  sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        draft_render._plan_tasks[self.hash] = (identity, future)
        future.set_exception(Fail('mix_failed', 'analysis failed'))
        self.assertEqual((await draft_render.draft_plan(**payload))['error'], 'mix_failed')

    async def test_lines_requires_completed_plan_and_rejects_unknown_mode(self):
        directory = self.root / ('draft-' + self.hash)
        directory.mkdir()
        (directory / 'prepare.json').touch()
        lab = self.root / 'lab'
        lab.mkdir()
        (lab / 'mix_full.py').touch()
        worker = types.SimpleNamespace(Fail=Fail, CACHE_DIR=self.root, LAB=lab,
                                       using=lambda key: nullcontext(),
                                       _mix_slots=types.SimpleNamespace(slot=lambda _: nullcontext()),
                                       answer_error=lambda exc: {'error': exc.code, 'detail': exc.detail})
        progress = draft_render._Progress()
        progress.start('queue')
        with patch.object(draft_source, '_worker', worker):
            with self.assertRaises(Fail) as failure:
                draft_render._run_impl(self.hash, self.render_id, self.url, draft_render.monotonic(),
                                       progress, 'lines')
            self.assertEqual(failure.exception.code, 'plan_missing')
            self.assertEqual((await draft_render.draft_render(**dict(self.payload, mix='unknown')))['error'],
                             'bad_request')

    async def test_plan_reuses_realtime_builder_and_publishes_last(self):
        directory = self.root / ('draft-' + self.hash)
        directory.mkdir()
        (directory / 'prepare.json').touch()
        for name in ('mix.wav', 'speech.flac', 'bg.flac'):
            (directory / name).touch()
        stems = draft_render._source_layout(directory / 'warm', directory)
        cache = directory / 'warm/source-cache'
        cache.mkdir()
        (cache / 'source.json').touch()
        payload = {'rows': [], 'voices': {}, 'samples': {}}
        failure = directory / 'warm/warm-failed-test'

        def build(base, name, until, actual, *, prepared_stems, source_cache, workers, wait_cache, cache_failure, cache_attempt):
            self.assertEqual((prepared_stems / 'mix.wav').resolve(), directory / 'mix.wav')
            self.assertEqual((prepared_stems / 'bandit_speech.flac').resolve(), directory / 'speech.flac')
            self.assertEqual((prepared_stems / 'bandit_bg.flac').resolve(), directory / 'bg.flac')
            self.assertFalse((base / 'plan/identity').exists())
            self.assertEqual(prepared_stems, stems)
            self.assertEqual(source_cache, cache)
            self.assertGreater(workers, 0)
            self.assertTrue(wait_cache)
            self.assertEqual(cache_failure, failure)
            self.assertEqual(cache_attempt, 'attempt123')
            self.assertEqual((name, until, actual), ('plan', None, payload))
            (base / 'plan').mkdir()
        worker = types.SimpleNamespace(Fail=Fail, CACHE_DIR=self.root,
                                       using=lambda key: nullcontext(), plan_blocking=build)
        with patch.object(draft_source, '_worker', worker):
            draft_render._build_plan(self.hash, payload, 'digest', cache_failure=failure, cache_attempt='attempt123')
        self.assertEqual((directory / 'plan-source/plan/identity').read_text(), 'digest')

    async def test_warm_and_lines_render_use_the_original_stems(self):
        directory = self.root / ('draft-' + self.hash)
        directory.mkdir()
        for name in ('mix.wav', 'speech.flac', 'bg.flac'):
            (directory / name).write_bytes(name.encode())
        warm_clip = draft_render._source_layout(directory / 'warm', directory)
        plan_clip = draft_render._source_layout(directory / 'fit', directory)
        for name, original in (('mix.wav', 'mix.wav'), ('bandit_speech.flac', 'speech.flac'),
                               ('bandit_bg.flac', 'bg.flac')):
            self.assertEqual((warm_clip / name).resolve(), directory / original)
            self.assertEqual((warm_clip / name).resolve(), (plan_clip / name).resolve())

    async def test_warm_and_plan_can_create_source_layout_concurrently(self):
        directory = self.root / ('draft-' + self.hash)
        directory.mkdir()
        for name in ('mix.wav', 'speech.flac', 'bg.flac'):
            (directory / name).touch()
        barrier = threading.Barrier(2, timeout=5)
        original = Path.symlink_to

        def link(path, target, *args, **kwargs):
            if path.name == 'mix.wav':
                barrier.wait()
            return original(path, target, *args, **kwargs)

        with patch.object(Path, 'symlink_to', link), ThreadPoolExecutor(max_workers=2) as pool:
            results = [pool.submit(draft_render._source_layout, directory / 'warm', directory) for _ in range(2)]
            self.assertEqual(results[0].result(timeout=5), results[1].result(timeout=5))

    async def test_plan_without_warm_starts_one_standard_warm(self):
        directory = self.root / ('draft-' + self.hash)
        directory.mkdir()
        (directory / 'prepare.json').touch()
        payload = {'audioHash': self.hash, 'rows': [{'start': 0, 'end': 1, 'speaker': 'a'}],
                   'voices': {'a': 'Kore'}, 'samples': {'Kore': 'd2F2'}}
        loop = asyncio.get_running_loop()
        warm, analysis = loop.create_future(), loop.create_future()
        started = asyncio.Event()
        worker = types.SimpleNamespace(Fail=Fail, CACHE_DIR=self.root, _cpu=None,
                                       using=lambda key: nullcontext(),
                                       answer_error=lambda exc: {'error': exc.code, 'detail': exc.detail})
        calls = []
        def submit(*args):
            calls.append(args)
            if len(calls) == 1:
                return warm
            started.set()
            return analysis
        with patch.object(draft_source, '_worker', worker):
            with patch.object(loop, 'run_in_executor', side_effect=submit):
                self.assertTrue((await draft_render.draft_plan(**payload))['pending'])
                self.assertIsNone(calls[0][-1])
                self.assertTrue((await draft_render.draft_plan(audioHash=self.hash))['pending'])
                await asyncio.wait_for(started.wait(), 1)
                self.assertFalse(warm.done())
                self.assertEqual(len(calls), 2)
                marker = directory / 'plan-source/plan'
                marker.mkdir(parents=True)
                (marker / 'identity').write_text(draft_render._plan_tasks[self.hash][0])
                analysis.set_result(None)
                await draft_render._plan_tasks[self.hash][1]
                warm.set_result({'ready': True})
                self.assertTrue((await draft_render.draft_plan(audioHash=self.hash))['ready'])

    async def test_plan_starts_analysis_while_warm_is_running(self):
        directory = self.root / ('draft-' + self.hash)
        directory.mkdir()
        (directory / 'prepare.json').touch()
        payload = {'audioHash': self.hash, 'rows': [{'start': 0, 'end': 1, 'speaker': 'a'}],
                   'voices': {'a': 'Kore'}, 'samples': {'Kore': 'd2F2'}}
        loop = asyncio.get_running_loop()
        warm = loop.create_future()
        analysis = loop.create_future()
        started = asyncio.Event()
        warm_progress = draft_render._Progress()
        draft_render._tasks[(self.hash, None)] = (warm, warm_progress)
        leases = []
        @contextmanager
        def using(key):
            leases.append(key)
            try:
                yield
            finally:
                leases.remove(key)
        worker = types.SimpleNamespace(Fail=Fail, CACHE_DIR=self.root, _cpu=None,
                                       using=using,
                                       answer_error=lambda exc: {'error': exc.code, 'detail': exc.detail})
        calls = []
        def submit(*args):
            calls.append(args)
            started.set()
            return analysis
        with patch.object(draft_source, '_worker', worker):
            with patch.object(loop, 'run_in_executor', side_effect=submit):
                self.assertTrue((await draft_render.draft_plan(**payload))['pending'])
                await asyncio.wait_for(started.wait(), 1)
                self.assertFalse(warm.done())
                self.assertEqual(calls[0][-1], warm_progress.failure_id)
                self.assertEqual(calls[0][-2], directory / 'warm' / ('warm-failed-' + warm_progress.failure_id))
                self.assertEqual(leases, ['draft-' + self.hash])
                self.assertTrue((await draft_render.draft_plan(audioHash=self.hash))['pending'])
                marker = directory / 'plan-source/plan'
                marker.mkdir(parents=True)
                (marker / 'identity').write_text(draft_render._plan_tasks[self.hash][0])
                analysis.set_result(None)
                await draft_render._plan_tasks[self.hash][1]
                warm.set_result({'ready': True})
                self.assertEqual(leases, [])
                self.assertTrue((await draft_render.draft_plan(audioHash=self.hash))['ready'])

    async def test_failed_warm_prevents_plan_start(self):
        directory = self.root / ('draft-' + self.hash)
        directory.mkdir()
        (directory / 'prepare.json').touch()
        payload = {'audioHash': self.hash, 'rows': [{'start': 0, 'end': 1, 'speaker': 'a'}],
                   'voices': {'a': 'Kore'}, 'samples': {'Kore': 'd2F2'}}
        warm = asyncio.get_running_loop().create_future()
        draft_render._tasks[(self.hash, None)] = (warm, draft_render._Progress())
        with patch.object(asyncio.get_running_loop(), 'run_in_executor') as submit:
            self.assertTrue((await draft_render.draft_plan(**payload))['pending'])
            warm.set_exception(Fail('mix_failed', 'warm failed'))
            with self.assertRaises(Fail):
                await draft_render._plan_tasks[self.hash][1]
            self.assertEqual((await draft_render.draft_plan(audioHash=self.hash))['error'], 'mix_failed')
            submit.assert_not_called()

    async def test_lines_mode_is_forwarded_to_background_render(self):
        directory = self.root / ('draft-' + self.hash)
        directory.mkdir()
        (directory / 'prepare.json').touch()
        worker = types.SimpleNamespace(Fail=Fail, CACHE_DIR=self.root, _cpu=None,
                                       using=lambda key: nullcontext(),
                                       answer_error=lambda exc: {'error': exc.code, 'detail': exc.detail})
        future = asyncio.get_running_loop().create_future()
        with patch.object(draft_source, '_worker', worker):
            with patch.object(asyncio.get_running_loop(), 'run_in_executor', return_value=future) as submit:
                self.assertTrue((await draft_render.draft_render(**dict(self.payload, mix='lines')))['pending'])
                self.assertEqual(submit.call_args.args[-1], 'lines')
        future.cancel()



if __name__ == '__main__':
    unittest.main()
