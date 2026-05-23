# Runpod Demucs (Music Source Separation)

Serverless music source separation on RunPod, powered by [Demucs v4](https://github.com/facebookresearch/demucs) (Hybrid Transformer Demucs, `htdemucs`).

Split any track into **vocals / drums / bass / other** (4-stem) or **vocals / drums / bass / other / guitar / piano** (6-stem with `htdemucs_6s`). Every stem is returned as a base64-encoded audio file (WAV by default, MP3 or FLAC on request).

The handler also bakes in the common "isolation" shortcuts most users actually want:

| Task | What you get |
| --- | --- |
| `separate` | All stems for the chosen model |
| `vocals` | Vocals stem only (saves bandwidth when that's all you need) |
| `instrumental` | All non-vocal stems summed into one track (peak-normalized) |
| `karaoke` | Alias of `instrumental` |
| `custom_stems` | A user-specified subset of stems (e.g. just `["bass","drums"]`) |

## Model comparison

| Model | Stems | Weights license | Speed (vs htdemucs) | Notes |
| --- | --- | --- | --- | --- |
| `htdemucs` (default) | 4 (drums/bass/other/vocals) | **CC-BY-NC** (non-commercial) | 1.0x | Best general-purpose 4-stem |
| `htdemucs_ft` | 4 | **CC-BY-NC** | ~4x slower | Per-stem fine-tuned, slightly higher quality |
| `htdemucs_6s` | 6 (+ guitar, piano) | **CC-BY-NC** | ~1.2x slower | Only model that returns guitar/piano stems |
| `mdx_extra` | 4 | **MIT** | ~1.3x slower | MDX-style architecture, **OK for commercial use** |
| `mdx_extra_q` | 4 | **MIT** | ~1.0x | Quantized `mdx_extra`, smaller footprint |
| `hdemucs_mmi` | 4 | **MIT** | ~1.0x | Hybrid Demucs trained on MMI |

> **License notice:** the Demucs **codebase** is MIT. The **weights** for `htdemucs`, `htdemucs_ft`, and `htdemucs_6s` are released under **CC-BY-NC** (research / non-commercial only). If you intend to deploy this commercially, switch to `mdx_extra`, `mdx_extra_q`, or `hdemucs_mmi`. The handler emits a `license_note` in the response whenever a CC-BY-NC model is used.

## Input schema

```jsonc
{
  "input": {
    // Provide exactly one of these (audio_urls / audios can be lists):
    "audio_url":  "https://...",                       // single URL
    "audio_b64":  "<raw base64 or data:audio/...;base64,...>",
    "audio_urls": ["https://...", "https://..."],
    "audios":     [{"type": "url", "data": "..."},
                   {"type": "b64", "data": "..."}],

    "task":   "separate",          // separate | vocals | instrumental | karaoke | custom_stems
    "model":  "htdemucs",          // see model table
    "stems":  ["bass", "drums"],   // only used for task=custom_stems

    "device":             "cuda",  // cuda | cpu | mps
    "gpu":                true,    // alternative to `device`
    "shifts":             0,       // 0..10  (equivariant shift averaging — quality vs time)
    "overlap":            0.25,    // 0..0.95 chunk overlap
    "split":              true,    // chunk long audio
    "segment":            null,    // override per-chunk length (seconds)

    "output_format":      "wav",   // wav | mp3 | flac
    "output_sample_rate": 44100,
    "mp3_bitrate":        320,
    "normalize":          true,    // peak-normalize each stem to <= 0.99
    "max_inputs":         16
  }
}
```

## Output JSON shape

```jsonc
{
  "results": [
    {
      "input":   {"kind": "audio_url", "label": "https://.../song.flac"},
      "separate_seconds": 8.41,
      "model":   "htdemucs",
      "task":    "separate",
      "n_stems": 4,
      "stems": {
        "drums":  {"audio_b64": "...", "format": "wav", "sample_rate": 44100,
                   "duration_sec": 187.3, "channels": 2},
        "bass":   {"audio_b64": "...", "format": "wav", "sample_rate": 44100,
                   "duration_sec": 187.3, "channels": 2},
        "other":  {"audio_b64": "...", "format": "wav", "sample_rate": 44100,
                   "duration_sec": 187.3, "channels": 2},
        "vocals": {"audio_b64": "...", "format": "wav", "sample_rate": 44100,
                   "duration_sec": 187.3, "channels": 2}
      }
    }
  ],
  "task":                  "separate",
  "model":                 "htdemucs",
  "device":                "cuda",
  "model_stems":           ["drums", "bass", "other", "vocals"],
  "available_stem_count":  4,
  "output_format":         "wav",
  "output_sample_rate":    44100,
  "mp3_bitrate":           320,
  "normalize":             true,
  "shifts":                0,
  "overlap":               0.25,
  "split":                 true,
  "segment":               null,
  "item_count":            1,
  "elapsed_seconds":       8.93,
  "license_note":          "htdemucs weights are CC-BY-NC: research/non-commercial use only. ..."
}
```

Per-stem errors are surfaced as `{"error": "..."}` in place of the audio fields. Per-input errors surface as `results[i].error`. Top-level errors short-circuit and return `{"error": "..."}`.

## Example payloads

### 1. Full 4-stem separation (default)
```json
{ "input": {
    "audio_url": "https://example.com/song.flac"
}}
```

### 2. Vocals only — fastest, smallest response
```json
{ "input": {
    "audio_url": "https://example.com/song.flac",
    "task": "vocals"
}}
```

### 3. Karaoke (instrumental) backing track
```json
{ "input": {
    "audio_url": "https://example.com/song.flac",
    "task": "karaoke",
    "output_format": "mp3",
    "mp3_bitrate": 320
}}
```

### 4. Custom: just bass and drums
```json
{ "input": {
    "audio_url": "https://example.com/song.flac",
    "task": "custom_stems",
    "stems": ["bass", "drums"]
}}
```

### 5. 6-stem separation (vocals + drums + bass + other + guitar + piano)
```json
{ "input": {
    "audio_url": "https://example.com/song.flac",
    "model": "htdemucs_6s",
    "task": "separate"
}}
```

### 6. Batch — process multiple tracks in one request
```json
{ "input": {
    "audios": [
      {"type": "url", "data": "https://example.com/a.mp3"},
      {"type": "url", "data": "https://example.com/b.wav"}
    ],
    "task": "vocals",
    "model": "htdemucs"
}}
```

### 7. Commercial-safe MIT weights with higher quality (shifts > 0)
```json
{ "input": {
    "audio_url": "https://example.com/song.flac",
    "model": "mdx_extra",
    "task": "separate",
    "shifts": 2,
    "overlap": 0.5
}}
```

### 8. Best 4-stem quality (`htdemucs_ft` + shifts) as FLAC
```json
{ "input": {
    "audio_url": "https://example.com/song.flac",
    "model": "htdemucs_ft",
    "task": "separate",
    "shifts": 2,
    "output_format": "flac"
}}
```

### 9. Raw base64 input
```json
{ "input": {
    "audio_b64": "data:audio/wav;base64,UklGRiQAAA...==",
    "task": "vocals"
}}
```

## Deployment

This is a standard RunPod Serverless worker. Push the directory to GitHub and import it through the RunPod **Hub** — `.runpod/hub.json` declares the presets and `.runpod/tests.json` declares the smoke tests RunPod will run before publishing.

To build locally:
```bash
docker build -t runpod-demucs .
docker run --rm --gpus all runpod-demucs   # GPU
docker run --rm runpod-demucs              # CPU fallback
```

The Dockerfile installs PyTorch with CUDA 12.1 wheels and pre-fetches `ffmpeg` + `libsndfile1` so any input format your client throws at the worker can be decoded. Demucs model weights are downloaded into `/root/.cache/torch/` on first use — keep the container disk at the default `15 GiB` so all presets fit.

## GPU vs CPU notes

| | GPU (RTX 4090) | CPU (16-core) |
| --- | --- | --- |
| `htdemucs`, 3-min song | ~6-10 s | ~60-90 s |
| `htdemucs_ft`, 3-min song | ~25-40 s | ~4-6 min |
| `htdemucs_6s`, 3-min song | ~8-15 s | ~80-120 s |

Demucs is fully functional on CPU but expect ~**10x slower** runs. If you need to fall back to CPU, set `DEMUCS_DEVICE=cpu` or pass `"device": "cpu"` in the request. On GPU the handler will automatically fall back to CPU if CUDA isn't actually available (e.g. when running the test harness).

## Local testing

The handler ships with a CPU-runnable test suite that stubs out Demucs, torch, torchaudio, soundfile, librosa, pydub, requests, and runpod, so it can be exercised on any laptop:

```bash
python3 test_handler.py
# ...
# ALL TESTS PASSED
```

## License

- Handler code: see repository root.
- Demucs code: MIT, copyright Meta Platforms.
- `htdemucs` / `htdemucs_ft` / `htdemucs_6s` model weights: **CC-BY-NC 4.0** (research / non-commercial only).
- `mdx_extra` / `mdx_extra_q` / `hdemucs_mmi` model weights: **MIT** (commercial use OK).
