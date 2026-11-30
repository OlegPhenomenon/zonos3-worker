"""Deterministic CPU reference for the separator's overlap-add partition grid."""
import unittest
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from . import draft_source

from . import sep


class FakeSeparator:
    def __init__(self, hop):
        self.hop = hop
        self.batch = 2

    def speech(self, x):
        # Same chunk ordering, reflect padding, periodic Hann and float32 overlap-add
        # as Separator.speech; this stand-in depends on the complete input chunk.
        channels, n = x.shape
        pad = sep.CHUNK - self.hop
        chunks = -(-(n + 2 * pad - sep.CHUNK) // self.hop) + 1
        end = (chunks - 1) * self.hop + sep.CHUNK - n - pad
        padded = np.pad(x, ((0, 0), (pad, end + pad)), mode='reflect' if n > 1 else 'constant')
        out = np.zeros_like(padded)
        window = (np.hanning(sep.CHUNK + 1)[:-1] / (sep.CHUNK / (2 * self.hop))).astype(np.float32)
        for k in range(chunks):
            chunk = padded[:, k * self.hop:k * self.hop + sep.CHUNK]
            # Two independent mono model items in every fixed-size batch.
            estimate = (chunk * np.float32(0.7) + chunk.mean(axis=1, keepdims=True)).astype(np.float32)
            out[:, k * self.hop:k * self.hop + sep.CHUNK] += estimate * window
        return out[:, pad:pad + n]


class SplitParity(unittest.TestCase):
    def test_whole_and_partitioned_are_sample_identical(self):
        rng = np.random.default_rng(932)
        with patch.object(sep, 'CHUNK', 32):
            model = FakeSeparator(16)
            for n in (1, 17, 32, 33, 48, 79, 160, 163, 257):
                audio = rng.normal(size=(2, n)).astype(np.float32)
                whole = model.speech(audio)
                for count in (1, 2, 3):
                    if (n + model.hop - 1) // model.hop < count:
                        continue
                    with self.subTest(samples=n, count=count):
                        pieces = [sep.separate_part(audio, model, i, count) for i in range(count)]
                        self.assertEqual([(a, b) for a, b, _ in pieces],
                                         [(0 if i == 0 else pieces[i-1][1], b)
                                          for i, (_, b, _) in enumerate(pieces)])
                        combined = np.concatenate([piece for _, _, piece in pieces], axis=1)
                        np.testing.assert_array_equal(combined, whole)

    def test_batch_composition_is_constrained(self):
        with patch.object(sep, 'CHUNK', 32):
            model = FakeSeparator(16)
            model.batch = 4
            with self.assertRaises(ValueError):
                sep.separate_part(np.zeros((2, 128), np.float32), model, 0, 2)
class AssemblyProtocol(unittest.TestCase):
    def test_worker_reassembles_lossless_parts_and_rejects_wrong_hash(self):
        class Fail(Exception):
            pass

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            h = 'a' * 32
            home = root / ('draft-' + h)
            home.mkdir()
            (home / 'mix.wav').write_bytes(b'mix')
            rng = np.random.default_rng(12)
            arrays = {name: rng.integers(-2**23, 2**23, size=(93, 2), dtype=np.int32) << 8
                      for name in ('speech', 'bg')}
            parts = []
            for i, (a, b) in enumerate(((0, 31), (31, 62), (62, 93))):
                info = {'index': i, 'count': 3, 'start': a, 'end': b, 'total': 93}
                row = {'part': info}
                for name, data in arrays.items():
                    path = home / (name + '.flac') if i == 0 else root / f'{i}-{name}.flac'
                    sf.write(str(path), data[a:b], 48000, subtype='PCM_24')
                    if i:
                        row[name] = {'url': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                if i:
                    parts.append(row)
                else:
                    (home / 'prepare.json').write_text(json.dumps({'durationMs': 2, 'timings': {}, 'sha256': {},
                                                                  'part': info}))
            worker = SimpleNamespace(CACHE_DIR=root, _prepare_slot=threading.Lock(), using=lambda _: nullcontext(),
                                     Fail=Fail, DOWNLOAD_TIMEOUT_S=30)

            def download(url, destination, max_bytes):
                shutil.copyfile(url, destination)

            with patch.object(draft_source, '_worker', worker), patch.object(draft_source, '_download', download):
                bad = [{**p, 'speech': dict(p['speech'])} for p in parts]
                bad[0]['speech']['sha256'] = '0' * 64
                with self.assertRaises(Fail):
                    draft_source._assemble(h, bad, False)
                result = draft_source._assemble(h, parts, True)
            self.assertEqual(set(result['sha256']), {'speech', 'bg', 'speech_asr'})
            info = sf.info(str(home / 'speech_asr.flac'))
            self.assertEqual((info.samplerate, info.channels, info.subtype), (16000, 1, 'PCM_16'))
            for name, data in arrays.items():
                actual, rate = sf.read(str(home / (name + '.flac')), dtype='int32', always_2d=True)
                self.assertEqual(rate, 48000)
                np.testing.assert_array_equal(actual, data)
                reference = root / f'whole-{name}.flac'
                sf.write(str(reference), data, 48000, subtype='PCM_24')
                self.assertEqual(reference.read_bytes(), (home / (name + '.flac')).read_bytes())




if __name__ == '__main__':
    unittest.main()
