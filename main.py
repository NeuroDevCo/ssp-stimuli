"""Create SSP-following and SSP-violating tones."""

from pathlib import Path
from typing import Sequence

import numpy as np
from rich.progress import track

from src import stimuli as stim

FILENAMES: dict[str, Sequence[str]] = {
    "following": ["bran", "brud", "from", "fros", "pras", "vlin", "vlug", "vros"],
    "violating": ["lbif", "lbug", "lvug", "rdos", "rfug", "rveg", "rvem", "rvug"],
}


def main(
    path: str | Path = Path("sounds", "raw"), **kwargs
) -> tuple[dict[str, stim.Tone], dict[str, stim.Audio]]:
    """Main script.

    Args:
        path (str | Path, optional): Path to sounds folder. Defaults to ``Path("sounds", "raw")``.
        **kwargs: Additional arguments passed to `add_formats`.
    """
    tones, audios = {}, {}
    files = list(Path(path).glob("*.wav"))

    for f in track(files, total=len(files)):
        condition = stim.classify_word(f.stem, FILENAMES)
        a = stim.Audio(f)
        t = stim.Tone(duration=a.duration, f0=np.nanmean(a.f0) + 100, sr=a.sr)
        t.add_formants(**kwargs)

        tmid = t.duration / 2
        shape = -1.0 if condition == "violating" else 1.0
        intensity = stim.make_intensity(
            smoothing=(50, 50), time=t.time, mid=tmid, shape=shape
        )

        t.add_intensity(intensity)
        t = stim.fade_in_out(t, span=0.05)

        outpath = Path("sounds", "tones")
        fn = f"{f.stem}-{condition}"
        t.save(outpath / Path(fn).with_suffix(".wav"))

        tones[fn] = t
        audios[fn] = a

    return tones, audios


if __name__ == "__main__":
    TONES, AUDIOS = main()
    stim.plot(TONES["bran-following"])
