from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import signal, stats
import soundfile as sf
import librosa
import matplotlib.pyplot as plt


class Audio:
    """Audio file."""

    def __init__(self, file: str | Path):
        x, sr = sf.read(file)
        self.wave: np.ndarray = x
        self.sr: int = sr
        self.duration: float = len(self.wave) / sr
        self.time: np.ndarray = np.linspace(0, self.duration, len(x))
        f0 = librosa.pyin(
            x,
            sr=sr,
            fmin=float(librosa.note_to_hz("C2")),
            fmax=float(librosa.note_to_hz("C7")),
        )
        self.f0, self.voicing, _ = f0
        self.intensity = librosa.feature.rms(y=x).T

    def __len__(self) -> int:
        return len(self.wave)

    def save(self, file: str | Path):
        """Save tone to WAV file.

        Args:
            file (str): Path to file.
        """
        sf.write(file, self.wave, self.sr, subtype="PCM_16")


class Tone(Audio):
    """Tone object."""

    def __init__(self, duration: float = 0.67, f0: int = 350, sr: int = 44_100):
        self.time = np.linspace(0, duration, int(np.rint(duration * sr)))
        self.wave = np.sin(2 * np.pi * f0 * self.time)
        self.sr = sr
        self.duration = duration
        self.f0 = np.repeat(f0, len(self.time))
        self.intensity = librosa.feature.rms(y=self.wave).T
        self.formants = None

    def add_formants(
        self,
        formants: Sequence[int] | np.ndarray | None = None,
        bandwidths: Sequence[int] | np.ndarray | None = None,
    ):
        """Add formants

        Args:
            formants (list[int] | np.ndarray, optional): _description_. Defaults to None.
            bandwidths (list[int] | np.ndarray, optional): _description_. Defaults to None.

        Returns:
            np.ndarray: Signal with formants.
        """
        if formants is None:
            formants = np.array([300, 870, 2240, 2950, 3900])
        if bandwidths is None:
            bandwidths = [60, 90, 150, 200, 250]
        formants = make_formants(time=self.time, formants=np.array(formants))
        self.formants = formants.T
        output = []
        for w, fd in zip(self.wave, formants):
            for f, bw in zip(fd, bandwidths):
                b, a = signal.iirpeak(f, Q=f / bw, fs=self.sr)
                sample = signal.lfilter(b, a, [w])[0]
            output.append(sample)
        return np.array(output)

    def add_intensity(self, x: np.ndarray):
        """Add intensity contour.

        Args:
            x (np.ndarray): signal with intensity contour.
        """
        self.intensity = x
        self.wave *= x
        self.wave /= np.max(np.abs(self.wave))


def triangular_pdf(
    x: np.ndarray, lower: float = 0.0, upper: float = 1.0, mid: float | None = None
) -> float:
    """Triangular function.

    This function creates the shape of the intensity contour, providing options to modify its mid point and its lower and upper limits.

    Args:
        x (np.ndarray): Time domain.
        lower (float, optional): Lower bound of the contour. Defaults to 0.
        upper (float, optional): Upper bound of the time domain. Defaults to 1.
        mid (float, optional): Inflexion point in the time domain. Defaults to the mid-point between a and b.

    Returns:
        float: Output of the function.
    """
    if mid is None:
        mid = (lower + upper) / 2
    if lower <= x < mid:
        return (x - lower) / ((upper - lower) * (mid - lower))
    if mid <= x <= upper:
        return (upper - x) / ((upper - lower) * (upper - mid))
    return 0.0


def make_intensity(
    time: np.ndarray,
    mid: float = 0.67 / 2,
    smoothing: tuple[float, float] | None = None,
    shape: float | np.float64 = 1.0,
    **kwargs,
) -> np.ndarray:
    """Make intensity contour.

    Args:
        time (np.ndarray): Time domain.
        mid (float, optional): Inflexion point of the intensity contour. Defaults to 0.67/2.
        smoothing (tuple[float, float] | None): Should the intensity contour be smoothed. Defaults to False. If a tuple, convolves the intensity contour with the probabily density function (PDF) of a Beta distribution with parameters a, b equal to the values of the provided tuple.
        shape (float | np.float64, optional): Constant to multiply the intensity curve by. Larger quantities increase the amplitude of the intensity contour, while values closer to zero attenuate it. Negative values make the curve peak at negative values. Defaults to 1.0 (the intensity contour is not modified).
        **kwargs: Additional arguments passed to ``triangular_pdf``.
    Returns:
        np.ndarray: Intensity contour.
    """
    time = np.linspace(0, 1, len(time))
    y = np.array([triangular_pdf(t, mid=mid, **kwargs) for t in time])
    if smoothing:
        a, b = smoothing
        beta = stats.beta.pdf(x=time, a=a, b=b)
        y = signal.fftconvolve(beta, y, "same")
    y = shape * y / y.max()
    return y


def make_formants(
    time: np.ndarray | Sequence[int | float],
    formants: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """
    Make formants array.

    Args:
        time (np.ndarray): Time domain in seconds.
        formants (list[int] | np.ndarray): List of the formants in Hz.

    Returns:
        np.ndarray: Array of formants.
    """
    if formants is None:
        formants = np.array([300, 870, 2240, 2950, 3900])
    formants = np.array(formants)

    return np.broadcast_to(formants, (len(time), *formants.shape)).T


def plot(x: Tone | Audio):
    """Plot sonority envelope and formants."""
    fig, (ax_int, ax_f0, ax_spec) = plt.subplots(ncols=1, nrows=3)
    ax_int.plot(x.time, x.wave, label="Signal", color="grey", lw=0.5)
    ax_int2 = ax_int.twinx()
    int_time = np.linspace(0, x.duration, len(x.intensity))
    ax_int2.plot(
        int_time,
        x.intensity,
        label="Intensity (dB)",
        color="tab:orange",
    )
    ax_int.set_ylabel("Amplitude (dB)")
    ax_int2.set_ylabel("Intenstiy (dB)", color="tab:orange")
    ax_int.set_xlabel("Time (s)")
    f0_time = np.linspace(0, x.duration, len(x.f0))
    ax_f0.plot(f0_time, x.f0)
    d = librosa.amplitude_to_db(
        np.abs(librosa.stft(x.wave, hop_length=1_024)), ref=np.max
    )
    librosa.display.specshow(
        d,
        sr=x.sr,
        ax=ax_spec,
        x_axis="time",
        y_axis="log",
        fmin=float(librosa.note_to_hz("C2")),
        fmax=2_048,
    )
    ax_spec.set(title="Log-frequency power spectrogram")
    fig.tight_layout()
    fig.show()
    fig.legend()


def fade_in_out(x: Tone | Audio, span: float = 0.4) -> Tone | Audio:
    """Fade in and out.

    Args:
        span (float, optional): Time span to be faded in and out, as a proportion of the time domain. Defaults to 0.4.

    Returns:
        Tone | Audio: Faded signal.
    """
    w = x.wave
    span = int(span * len(w))
    w[:span] = w[:span] * np.float64(np.linspace(0, 1, int(span)))
    w[len(w) - span :] = w[len(w) - span :] * np.linspace(1, 0, int(span))
    x.wave = w

    return x


def get_bound_intensity_time(
    x: Tone | Audio,
    which: str = "max",
    span: tuple[float, float] | np.ndarray = (0.2, 0.8),
) -> float:
    """Get time of minimum intensity in a given time span.

    Args:
        x (Tone | Audio): Tone or Audio.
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

    n_time, n_int = len(x), len(x.intensity)
    span = np.rint(np.array([s * n_int for s in span]))
    tidx = fun(x.intensity[int(span[0]) : int(span[1])]) / n_int

    return x.time[int(tidx * n_time)]


def classify_word(x: str, lookup: dict[str, Sequence[str]]) -> str:
    """Classify word as SSP-following or violating.

    Args:
        x (str): Word to classify.
        lookup (dict[str, Sequence[str]]): Lookup dictionary used to classify the words. Each element should consist in the word (key)-condition (value) pair.

    Raises:
        KeyError: Word not present in lookup dictionary FILENAMES.

    Returns:
        str: Condition the word belongs to.
    """
    for k, v in lookup.items():
        if x in v:
            return k

    raise KeyError(f"{x} not found in filenames")
