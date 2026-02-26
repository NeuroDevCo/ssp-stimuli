from pathlib import Path
from typing import Sequence

import numpy as np
from rich.progress import track

from src import stimuli as stim

FILENAMES: dict[str, Sequence[str]] = {
    "following": ["bran", "brud", "from", "fros", "pras", "vlin", "vlug", "vros"],
    "violating": ["lbif", "lbug", "lvug", "rdos", "rfug", "rveg", "rvem", "rvug"],
}

tones, audios = {}, {}
files = list(Path("sounds", "raw").glob("*.wav"))

grades = list(np.linspace(-1, 1, 2))
outpath = Path("sounds", "tones-graded")


for f in track(files, total=len(files)):
    condition = stim.classify_word(f.stem, FILENAMES)
    a = stim.Audio(f)
    t = stim.Tone(duration=a.duration, f0=np.nanmean(a.f0) + 100, sr=a.sr)
    t.add_formants()

    tmid = t.duration / 2
    for idx, shape in enumerate(grades):
        intensity = stim.make_intensity(
            smoothing=(50, 50), time=t.time, mid=tmid, shape=shape
        )
        if isinstance(t, stim.Tone):
            t.add_intensity(intensity)
        t = stim.fade_in_out(t, span=0.05)

        fn = f"{f.stem}-{condition}-{shape}"
        print(fn)
        t.save(outpath / Path(fn).with_suffix(".wav"))

        tones[fn] = t
        audios[fn] = a

stim.plot(tones["bran-following--1.0"])
