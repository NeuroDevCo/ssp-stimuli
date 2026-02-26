"""Make tones for SSP studies.

This code takes the original audios from Gómez et al. (2014) and synthesises tones with equivalent F0, then applies an convex (following) or concave intensity (violating) contour with similar peak as in the intensity contour of the original audio.
"""

from pathlib import Path

import librosa
import numpy as np
from scipy import stats, signal
import soundfile as sf
from rich.progress import track

AMP: float = 1.0
FORMANTS: np.ndarray = np.array([300, 870, 2_240, 2_950, 3_900])
BANDWIDTHS: np.ndarray = np.array([60, 90, 150, 200, 250])


def sine_wave(
    duration: float = 1.0, amp: float = AMP, f0: float = 440.0, sr: int = 44_100
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesise a tone with duration, maximum amplitude, F0 and sampling rate.

    Args:
        duration (float, optional): Duration of the audio in seconds. Defaults to 1.0.
        amp (float, optional): Maximum amplitude (unitless). Defaults to 1.0.
        f0 (float, optional): Fundamental frequency of the tone. Defaults to 440.0.
        sr (int, optional): Sampling rate. Defaults to 44_100.

    Returns:
        tuple[np.ndarray, np.ndarray]: Tone signal and time dimension.
    """
    time = np.linspace(0, duration, int(np.rint(duration * sr)))
    return amp * np.sin(2 * np.pi * f0 * time), time


def make_intensity(
    time: np.ndarray,
    mu: float | np.ndarray = 0.6,
    phi: float | np.ndarray = 10,
    grade: float = 1,
) -> np.ndarray:
    """Make intensity contour.

    This function uses the (re-parameterized) probabilistic beta distribution to draw a contour that contains all of its probability mass between 0 and time of audio offset.

    Args:
        time (np.ndarray): Time domain of to draw the intensity contour on top of.
        mu (float | np.ndarray, optional): Peak time of the distribution (parameter mu or mode of the beta distribution). Defaults to 0.6.
        phi (float | np.ndarray, optional): Precision of the distribution (parameter phi of the beta distribution). Larger values lead to narrower distributions around the peak. Defaults to 10.
        grade (float, optional): Amplitude of the distribution. If negative, inverts the intensity contour. Defaults to 1.0 (leaves the contour unmodified).

    Returns:
        np.ndarray: Values of the resulting intensity contour.
    """
    x = np.linspace(0, 1, len(time))
    a = mu * phi
    b = (1 - mu) * phi
    y = stats.beta(a, b).pdf(x)
    # y /= y.max()
    # y *= abs(grade)

    if 0 > grade:
        return 1 - y

    return y


def min_max(
    x: np.ndarray, limits: tuple[float | None, float | None] = (-1, 1)
) -> np.ndarray:
    """Normalise the amplitude of the audio signal to constrain it between two values.

    Args:
        x (np.ndarray): Audio signal.
        limits (tuple[float  |  None, float  |  None], optional): Lower and upper boundaries of the resulting signal. Defaults to (-1, 1).

    Returns:
        np.ndarray: Normalized audio signal.
    """
    lower, *_, upper = limits
    lower = x.min() if lower is None else lower
    upper = x.max() if upper is None else upper

    return lower + (((x - x.min()) * (upper - lower)) / (x.max() - x.min()))


def fade_in_out(x: np.ndarray, span: float = 0.1) -> np.ndarray:
    """Fade in and out.

    Args:
        span (float, optional): Time span to be faded in and out, as a proportion of the time domain. Defaults to 0.4.

    Returns:
        np.ndarray: Faded signal.
    """
    n = len(x)
    span = int(span * n)
    x[:span] = x[:span] * np.float64(np.linspace(0, 1, int(span)))
    x[n - span :] = x[n - span :] * np.linspace(1, 0, int(span))

    return x


def add_formants(
    x: np.ndarray,
    formants: np.ndarray,
    bandwidths: np.ndarray | None = None,
    sr: int = 44_100,
) -> np.ndarray:
    """Add formants

    Args:
        x (np.ndarray): Audio signal.
        formants (Sequence[int] | np.ndarray, optional): Frequency of the desired formants. Defaults to None.
        bandwidths (Sequence[int] | np.ndarray, optional): Bandwidth of the formants. Defaults to None.
        sr (float, optional): Sampling rate of the signal.

    Returns:
        np.ndarray: Signal with formants.
    """
    time = np.arange(len(x)) / sr
    formants = np.broadcast_to(formants, (len(time), *formants.shape))

    output = []
    for w, fd in zip(x, formants):
        for f, bw in zip(fd, bandwidths):
            b, a = signal.iirpeak(f, Q=f / bw, fs=sr)
            sample = signal.lfilter(b, a, [w])[0]
        output.append(sample)

    return np.array(output)


def add_formants2(
    x: np.ndarray,
    formants: np.ndarray,
    bandwidths: np.ndarray | None = None,
    sr: int = 44_100,
) -> np.ndarray:
    """Add formants

    Args:
        x (np.ndarray): Audio signal.
        formants (Sequence[int] | np.ndarray, optional): Frequency of the desired formants. Defaults to None.
        bandwidths (Sequence[int] | np.ndarray, optional): Bandwidth of the formants. Defaults to None.
        sr (float, optional): Sampling rate of the signal.

    Returns:
        np.ndarray: Signal with formants.
    """
    time = np.arange(len(x)) / sr
    # formants = np.broadcast_to(formants, (len(time), *formants.shape))

    output = x.copy()
    for freq in librosa.note_to_hz(["C5", "E5", "G5", "C5"]):
        output += np.sin(2 * np.pi * freq * time)

    return output


def make_tone(
    duration: float = 1.0, amp: float = AMP, sr: int = 44_100, f0: float = 200, **kwargs
) -> np.ndarray:
    """Synthesise tone with derised duration, maximum amplitude sampling rate, and intensity contour.

    Args:
        duration (float, optional): Duration of the audio, in seconds. Defaults to 1.0.
        amp (float, optional): Maximum amplitude of the audio (unitless). Defaults to 1.0.
        sr (int, optional): Sampling rate of the audio. Defaults to 44_100.
        f0 (float, optional): Fundamental frequency of the tone. Defaults to 200.

    Returns:
        np.ndarray: Synthesised tone.
    """
    y, time = sine_wave(duration=duration, sr=sr, f0=f0)
    y = add_formants2(y, FORMANTS, BANDWIDTHS, sr)
    y *= make_intensity(time, **kwargs)
    y = min_max(y)
    y = fade_in_out(y, 0.05)

    return y


def get_f0(x: np.ndarray, sr: float = 44_100) -> np.ndarray:
    """Get average fundamental frequency (F0) of audio.

    Args:
        x (np.ndarray): Audio signal.
        sr (float, optional): Sampling rate of the audio signal. Defaults to 44_100.

    Returns:
        np.ndarray: Mean fundamental frequency.
    """
    fmin, fmax = librosa.note_to_hz("C2"), librosa.note_to_hz("C7")
    f0, *_ = librosa.pyin(x, sr=sr, fmin=float(fmin), fmax=float(fmax))

    return np.nanmean(f0)


def get_boundary_time(
    x: np.ndarray,
    time: np.ndarray,
    intensity: np.ndarray,
    which: str = "max",
    span: tuple[float, float] | np.ndarray = (0.2, 0.8),
) -> float:
    """Get time of minimum intensity in a given time span.

    Args:
        x (np.ndarray): Tone or Audio.
        which (str, optional): Which bound to calculate: "max" (default) or "min".
        span (tuple[float, float], optional): Time span in which to calculate the minimum. Defaults to (0.2, 0.8).

    Returns:
        float: Time of minimum intensity.
    """
    if which == "max":
        fun = np.argmax
    elif which == "min":
        fun = np.argmin
    else:
        raise ValueError("which must be 'min' or 'max'")

    n_time, n_int = len(x), len(intensity)
    span = np.rint(np.array([s * n_int for s in span]))
    tidx = fun(intensity[int(span[0]) : int(span[1])]) / n_int

    return time[int(tidx * n_time)]


def main(path: str | Path = Path("sounds", "raw")) -> dict[str, np.ndarray]:
    """Main script.

    Args:
        path (str | Path, optional): Path to sounds folder. Defaults to ``Path("sounds", "raw")``.
    """
    path = Path(path)
    tones = {}
    files = list(path.glob("*.wav"))
    grades = np.linspace(-1, 1, 6)

    for f in track(files, total=len(files)):
        y, sr = sf.read(str(f))
        dur = len(y) / sr
        orig_f0 = get_f0(y, sr) + 100
        orig_int = librosa.feature.rms(y=y).T

        peak_time = get_boundary_time(y, np.arange(len(y)) / sr, orig_int)
        for grade in grades:
            fn = Path(f"{f.stem}_{grade:.2f}.wav")
            path = Path("sounds") / "tones" / fn

            t = make_tone(dur, sr=sr, f0=orig_f0, mu=peak_time, grade=grade)
            tones[fn.stem] = t

            sf.write(str(path), t, sr, subtype="PCM_16")

    return tones


if __name__ == "__main__":
    TONES = main()
