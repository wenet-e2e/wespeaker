import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path


class ShardListTest(unittest.TestCase):

    def test_worker_error_keeps_the_previous_shards_and_list(self):
        script = Path(
            __file__).resolve().parents[1] / 'tools' / 'make_shard_list.py'
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scp = root / 'wav.scp'
            speakers = root / 'utt2spk'
            output = root / 'shards'
            listing = root / 'train.list'
            scp.write_text('a first.wav\nb second.wav\n')
            speakers.write_text('a alice\nb bob\n')
            (root / 'first.wav').write_bytes(b'first')
            (root / 'second.wav').write_bytes(b'second')
            cmd = [
                sys.executable,
                str(script), '--num_threads', '2', '--num_utts_per_shard', '1',
                str(scp),
                str(speakers),
                str(output),
                str(listing)
            ]
            subprocess.run(cmd, cwd=root, check=True, timeout=45)
            original = listing.read_bytes()
            paths = [Path(p) for p in original.decode().splitlines()]
            self.assertEqual(len(paths), 2)
            with tarfile.open(paths[1]) as archive:
                self.assertEqual(archive.extractfile('b.spk').read(), b'bob')
            archives = [p.read_bytes() for p in paths]

            (root / 'first.wav').write_bytes(b'changed')
            scp.write_text('a first.wav\nb missing.wav\n')
            result = subprocess.run(cmd,
                                    cwd=root,
                                    capture_output=True,
                                    timeout=45)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b'missing.wav', result.stderr)
            self.assertEqual(listing.read_bytes(), original)
            self.assertEqual([p.read_bytes() for p in paths], archives)
            self.assertEqual(set(output.iterdir()), set(paths))
