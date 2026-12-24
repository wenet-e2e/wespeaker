import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path


class DurationTest(unittest.TestCase):

    def test_wav_scp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scp = root / 'wav.scp'
            output = root / 'utt2dur'
            with scp.open('w', encoding='utf-8') as stream:
                for channels in (1, 2):
                    path = root / f'test  clip {channels}.wav'
                    with wave.open(str(path), 'wb') as wav:
                        wav.setparams((channels, 2, 16000, 0, 'NONE', ''))
                        wav.writeframes(bytes(8000 * channels))
                    stream.write(f'utt{channels}\t{path}\n')
            script = Path(
                __file__).resolve().parents[1] / 'tools' / 'wav2dur.py'
            summary = subprocess.check_output(
                [sys.executable,
                 str(script),
                 str(scp), str(output)],
                text=True)
            self.assertEqual(output.read_text(), 'utt1 0.25\nutt2 0.25\n')
            self.assertIn('process 2 utts', summary)
            self.assertIn('total 0.5 s', summary)
