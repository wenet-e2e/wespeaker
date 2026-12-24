import random
import tempfile
import unittest
from pathlib import Path

from tools.generate_calibration_trial import main


class CalibrationTest(unittest.TestCase):

    def test_distinct_recordings(self):
        with tempfile.TemporaryDirectory() as tmp:
            durations = Path(tmp) / 'utt2dur'
            trials = Path(tmp) / 'trials'
            durations.write_text('a/s1 3\na/s2 4\na/l1 8\na/l2 9\n'
                                 'b/s1 3\nb/l1 7\n')
            state = random.getstate()
            self.addCleanup(random.setstate, state)
            random.seed(0)
            main(durations, trials, each_trial_num=20)
            lines = trials.read_text().splitlines()
            self.assertEqual(len(lines), 60)
            for i, line in enumerate(lines):
                enroll, test, label = line.split()
                self.assertNotEqual(enroll, test)
                self.assertEqual(enroll[0] == test[0], label == 'target')
                pair = ('ss', 'sl', 'll')[i % 6 // 2]
                self.assertEqual(enroll[2] + test[2], pair)

    def test_no_eligible_enrollment(self):
        with tempfile.TemporaryDirectory() as tmp:
            durations = Path(tmp) / 'utt2dur'
            trials = Path(tmp) / 'trials'
            durations.write_text('a/s 3\na/l 8\nb/s 3\nb/l 7\n')
            with self.assertRaisesRegex(ValueError, 'distinct'):
                main(durations, trials, each_trial_num=2)
            self.assertFalse(trials.exists())
