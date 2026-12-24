#!/usr/bin/env python3
# encoding: utf-8

import sys

import soundfile


def get_duration(path):
    try:
        info = soundfile.info(path)
    except RuntimeError:
        # Retain the decoder fallback for formats libsndfile cannot open.
        import torchaudio
        waveform, rate = torchaudio.load(path)
        return waveform.shape[-1] / float(rate)
    return info.frames / float(info.samplerate)


scp = sys.argv[1]
dur_scp = sys.argv[2]

with open(scp, 'r') as f, open(dur_scp, 'w') as fout:
    cnt = 0
    total_duration = 0
    for l in f:
        wav_id, fname = l.strip().split(maxsplit=1)
        cnt += 1
        duration = get_duration(fname)
        total_duration += duration
        fout.write('{} {}\n'.format(wav_id, duration))
    print('process {} utts'.format(cnt))
    print('total {} s'.format(total_duration))
