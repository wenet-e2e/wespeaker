import io
import unittest

import numpy as np
from scipy.io import wavfile

from tools.make_shard_list import apply_vad


class ShardVadTest(unittest.TestCase):

    def test_vad_keeps_sample_values_and_channels(self):
        mono = np.arange(32, dtype=np.int16) * 1000
        for audio in (mono, mono.astype(np.float32) / 32768,
                      np.column_stack((mono, -mono))):
            with self.subTest(dtype=audio.dtype, shape=audio.shape):
                source = io.BytesIO()
                wavfile.write(source, 8000, audio)
                vad = [('0', '0.001'), ('0.002', '0.003')]
                data = apply_vad(source.getvalue(), vad)
                rate, actual = wavfile.read(io.BytesIO(data))
                self.assertEqual(rate, 8000)
                self.assertEqual(actual.dtype, audio.dtype)
                expected = np.concatenate([audio[:8], audio[16:24]])
                np.testing.assert_array_equal(actual, expected)
