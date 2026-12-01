# EEEM030 Coursework 2 · Group 3 data preparation

**Start here.** Open a terminal in the repository’s data_prep folder, and run the two commands below in a Python environment. The first checks the saved features. The second shows the first development training example and the shapes your model will receive. Only NumPy is needed to use the prepared data.

```sh
python validate.py prepared
python inspect_example.py
```

If NumPy is missing, run `python -m pip install numpy` in that environment.

The editable two-page **Data_Preparation_Chapter_Draft.docx** contains the split table, a worked numerical example, the spectrogram figure and its interpretation. Review it and agree chapter cross-references with the model authors before merging it into the joint report.

The release was generated with Python 3.12.14, NumPy 2.3.5, Pillow 13.0.0 and VLC 3.0.21 on macOS. A second full extraction from the original ZIPs reproduced the complete feature arrays, labels and split manifest exactly in this environment.

## What one training example means

Each MP3 contains one spoken word. The filename provides its target word and index. A spectrogram represents energy at different frequencies as the recording progresses. Every 10 ms, preparation takes another 25 ms window of speech, measures its frequency content, and summarises it in 80 bands. Taking the logarithm makes quieter speech detail easier to compare with louder regions. A recording with T frames produces a T × 80 matrix.

The feed-forward network (FFN) needs the same number of inputs for every clip. The first 80 numbers in its vector are the time averages of the bands, and the next 80 are their maxima. These 160 numbers describe typical energy and peak energy, but lose the order of events. The Transformer can use that order because it receives the full sequence. The effect on recognition accuracy is a question for the group’s model experiments.

## Handing the data to the model authors

| File or array | Contents | Intended use |
|---|---|---|
| `prepared/train.npz` | 264 clips from 24 development speaker IDs | Fit model weights |
| `prepared/validation.npz` | 66 clips from six other development speaker IDs | Compare settings and choose stopping point |
| `prepared/test.npz` | 121 clips from the separate evaluation archive | Final evaluation after selecting settings |
| `pooled` | Float32 array (clips, 160) | Same input for the NumPy and PyTorch FFNs |
| `sequences` | Float32 array (clips, longest frame count in this split, 80) | Input to the attention or Transformer model |
| `lengths` and `padding_mask` | Integer true frame counts and Boolean mask (clips, time) | True means padding. Exclude padding from attention keys and time pooling |
| `labels` and `filenames` | One zero-based integer target and one source filename per row | Trace predictions and compare models on identical examples |
| `prepared/labels.json` | Word at each array index is the corresponding target | Label confusion matrices and interpret predictions |
| `prepared/manifest.csv` | One row per clip, with source, split, word, speaker ID when known, duration, frame count, array row index, and original/decoded audio hashes | Audit data or locate a specific word |
| `prepared/normalisation.npz` | Per-band training means and standard deviations in log-power units | Apply the same transformation to newly extracted features |
| `prepared/log_mel_examples.png` | Four labelled training spectrograms | Use and interpret in the individual chapter |
| `prepared/audit.json` | Exact counts, feature dimensions, random seed, split membership and archive hashes | Reproduce the setup in the report |

```python
import numpy as np
with np.load("prepared/train.npz", allow_pickle=False) as data:
    x_ffn = data["pooled"]           # (batch, 160) after selecting a batch
    x_attention = data["sequences"]  # (batch, frames, 80) after selecting a batch
    ignore = data["padding_mask"]    # True where the time step contains no speech frame
    y = data["labels"]               # class indices 0 through 10
```

For PyTorch, pass `torch.from_numpy(x_ffn)` and `torch.from_numpy(y)` to the FFN training code. For a batch-first Transformer encoder use the sequence and pass its mask as `src_key_padding_mask`. For custom attention mask padded key scores before softmax, then exclude padded query positions when pooling for classification. Split files can have different time dimensions. The saved features already use the training normalisation.

**Classifier output size.** The overview, Table 1 and both archives identify 11 words. Section 2 also contains a line specifying 10 outputs. Preparation keeps all 11 and uses label 10 for “heard”. Use 11 logits for the supplied data. The filename word `whod` corresponds to “who’d” in Table 1.

## Rebuild from the module archives

Use Python ≥3.9, NumPy ≥1.20, Pillow ≥9.1 and the VLC 3 desktop/command-line executable (tested on macOS). Download and install VideoLAN VLC if your system has no VLC executable. The Python package named vlc alone does not provide the executable. Original MP3 archives are supplied separately on SurreyLearn.

```sh
python -m pip install numpy pillow
python prepare.py --dev "/path/to/EEEM030cw2-DevelopmentSet-2025.zip" --evaluation "/path/to/EEEM030cw2-EvaluationSet-2025.zip" --out prepared
python validate.py prepared
```

Replace the two paths with the real ZIP paths. The script uses VLC from PATH or the macOS application bundle. Pass `--vlc "/path/to/vlc"` to select a different executable. Use a fresh output directory if comparing runs. To inspect one training example after rebuilding elsewhere, use `python inspect_example.py /path/to/output`.

## Implementation choices

- Decode each MP3 to signed 16-bit, 16 kHz mono PCM. Keep the whole decoded clip, including leading and trailing low-energy regions. Scale the samples by 32768. No trimming or augmentation occurs during preparation.
- Use a periodic 400-sample Hann window, a 160-sample hop, and a 512-point real FFT. The first window starts at sample zero. Only the final incomplete frame gets zero padding. Divide squared FFT magnitude by 512, project onto 80 triangular filters between 0 and 8 kHz with HTK mel-spaced centres, then compute 10 × log10 of the band power with a floor of 10⁻¹⁰. There is no mel-filter area normalisation.
- Select six of the 30 sorted development speaker IDs using NumPy’s default random generator with seed 30. Each development ID provides one clip per word. Put every clip from a chosen speaker in the same split. The evaluation naming scheme includes a recording code; the brief does not establish a speaker identity for it. Train–validation speaker separation is verified. Speaker independence of final evaluation is unknown.
- Estimate one mean and population standard deviation per band from the concatenated, valid training frames. Each frame gets equal weight. Apply the training values to every split before time pooling. The per-band standard deviation is floored at 10⁻⁶. Add batch-level zero padding after normalisation; track it with the mask.
- The validator checks class coverage, alignment of labels and filenames, disjoint development speakers, decoded/encoded SHA-256 overlaps across splits, true lengths, finite values, pooling and training-set statistics. Hashes detect exact copies. They cannot identify a common speaker or a differently encoded repeat.

## Sources and attribution for the technical report

- Philip Jackson, University of Surrey (2026), *EEEM030 Group Assignment 2: Speech Recognition*, §§1–2 and Table 1. The specification, vocabulary and two data archives came from the module.
- NumPy provided FFTs, array operations, random sampling and storage in `prepare.py`. Filter-bank construction, window placement, pooling, split rules and padding are explicit in the file. [NumPy real FFT](https://numpy.org/doc/stable/reference/generated/numpy.fft.rfft.html) · [NumPy random generator](https://numpy.org/doc/stable/reference/random/generator.html)
- VideoLAN VLC provided MP3 decoding, mono conversion and resampling, invoked in `prepare.py` in `decode`. [VideoLAN VLC](https://www.videolan.org/vlc/)
- Pillow provided image rendering in `plot_examples.py`. The colour mapping and layout are defined in that script. [Pillow](https://python-pillow.org/)
- Generative AI helped write and debug the code, verify the results, and draft the text. Review the implementation, interpret the examples yourself, and describe your own contributions accurately in the group report. Teammates who use these features should cross-reference the data-preparation chapter, as requested in §1.
