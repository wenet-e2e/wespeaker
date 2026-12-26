import tempfile
import unittest
from pathlib import Path

import kaldiio
import numpy as np

from wespeaker.diar import make_rttm, spectral_clusterer, umap_clusterer


class RecordingIdTest(unittest.TestCase):

    def test_clusterers_group_by_the_complete_recording_id(self):
        keys = [
            'meeting-room-1-00000000-00001000-00000000-00000100',
            'meeting-room-2-00000000-00001000-00000000-00000100',
            'meeting-room-1-00001000-00002000-00000000-00000100',
            'plain-00000000-00001000-00000000-00000100',
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ark = Path(tmp) / 'input.ark'
            scp = Path(tmp) / 'input.scp'
            with kaldiio.WriteHelper(f'ark,scp:{ark},{scp}') as writer:
                for i, key in enumerate(keys):
                    writer(key, np.array([i, i + 1], dtype=np.float32))

            for module in (spectral_clusterer, umap_clusterer):
                with self.subTest(module=module.__name__):
                    groups, vectors = module.read_emb(str(scp))
                    self.assertEqual(
                        groups, [[keys[0], keys[2]], [keys[1]], [keys[3]]])
                    np.testing.assert_array_equal(vectors[0], [[0, 1], [2, 3]])

    def test_rttm_keeps_the_id_and_uses_the_last_four_time_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels = Path(tmp) / 'labels'
            labels.write_text(
                'meeting-room-1-00001000-00002000-00000010-00000060 2\n'
                'plain-00000000-00001000-00000000-00000050 1\n',
                encoding='utf-8')
            result = make_rttm.merge_segments(make_rttm.read_labels(labels))
            self.assertEqual(result, [('meeting-room-1', 1.1, 1.6, '2'),
                                      ('plain', 0.0, 0.5, '1')])
