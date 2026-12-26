import tempfile
import unittest
from pathlib import Path

import kaldiio
import numpy as np

from tools.vector_mean import compute_vector_mean


class VectorMeanTest(unittest.TestCase):

    def test_whitespace_separated_utterances(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ark = root / 'input.ark'
            scp = root / 'input.scp'
            with kaldiio.WriteHelper(f'ark,scp:{ark},{scp}') as writer:
                writer('u1', np.array([1, 6], dtype=np.float32))
                writer('u2', np.array([3, 2], dtype=np.float32))
                writer('u3', np.array([9, 0], dtype=np.float32))

            manifest = root / 'spk2utt'
            manifest.write_text('a   u1\t u2\n  \n b\tu3\n', encoding='utf-8')
            output = root / 'mean.ark'
            compute_vector_mean(str(manifest), str(scp), str(output))

            vectors = dict(kaldiio.load_ark(str(output)))
            self.assertEqual(set(vectors), {'a', 'b'})
            np.testing.assert_array_equal(vectors['a'], [2, 4])
            np.testing.assert_array_equal(vectors['b'], [9, 0])

    def test_missing_utterances_identify_the_manifest_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'spk2utt'
            manifest.write_text('a u1\n\nb\n', encoding='utf-8')
            output = root / 'mean.ark'
            with self.assertRaisesRegex(ValueError, r'spk2utt:3'):
                compute_vector_mean(str(manifest), str(root / 'input.scp'),
                                    str(output))
            self.assertFalse(output.exists())
