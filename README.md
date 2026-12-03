# ssp-stimuli

Scripts and materials to generate the stimuli for the **Sonority Sequencing Principle (SSP)** line of research from the Gates to Language (GaLa) ERC project.

**Authors**: Gonzalo García-Castro and Flora Chartier.

## Repository organization

* **sounds**: WAV original and derived files.
    + **raw**: Original sound files from Gómez et al. (2014).
    + **tones**: Synthesized tones with same duration and average F0 as those from Gómez et al. (2014).
* **main.py**: Main script to synthesize the tones.

## To reproduce


1) Download the original WAV files from Gómez et al. (2014) into the data/raw/ folder.
2) Install the [uv](https://docs.astral.sh/uv/getting-started/installation/) package. We use uv to manage Python dependencies. 

```bash
uv sync
uv run main.py
```

The synthesised tones will be saved as WAV files in the data/tones/ folder.


