"""Offline tests of the isolated draft render progress protocol."""
import asyncio
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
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


if __name__ == '__main__':
    unittest.main()
