# supercut

Build a "supercut" from one or more long videos: find every spoken occurrence of a
target word, cut a precise clip around each one, stamp a running count overlay on it,
and concatenate them all into a single output video.

The headline challenge is **scale** — inputs are multi-hour recordings, so nothing in
the pipeline loads a whole audio or video file into memory, and an interrupted
transcription resumes rather than restarts.

```
videos ──> extract audio ──> transcribe (whisper.cpp) ──> match word
                                                              │
output <── concat <── cut + overlay (ffmpeg) <── keep primary speaker <── merge windows <── forced-align timestamps
```

> [!WARNING]
> Extremely vibecoded. I have lost track of the exact code that is in this repo.

## Requirements

External tools (must be on `PATH`):

- **`whisper-server`** — the [whisper.cpp](https://github.com/ggerganov/whisper.cpp)
  HTTP server binary (build target `whisper-server`).
- **`ffmpeg` with the `drawtext` filter** — a libfreetype build, e.g. Homebrew
  `ffmpeg-full` or a distro's full ffmpeg. Needed for the count overlay.
- **`ffprobe`** — usually shipped alongside ffmpeg.

Models (pass with `--model` / `--vad-model`):

- A whisper.cpp **ggml transcription model**, e.g. `ggml-large-v3-turbo-q5_0.bin`.
- A **Silero VAD ggml model**, e.g. `ggml-silero-v5.1.2.bin` (VAD is always on).

Python (see `pyproject.toml`, Python ≥ 3.14): `torch`, `torchaudio`, `tqdm`, plus
`speechbrain` + `scipy` for the primary-speaker filter. The wav2vec2 (`MMS_FA`) and
ECAPA-TDNN (`spkrec-ecapa-voxceleb`, ~80 MB) checkpoints are downloaded on first use.

## Quick start

```bash
uv run supercut.py day1.mp4 day2.mp4 \
    --word beautiful \
    --model models/ggml-large-v3-turbo-q5_0.bin \
    --vad-model models/ggml-silero-v5.1.2.bin \
    -o supercut.mp4
```

Audio is inferred per video as `<video>.wav` (extracted on first run if missing).
Transcript and alignment results are cached under `.transcript_cache/`, so re-runs —
and resumed runs after a Ctrl-C — skip work already done.

## Hard constraints (do not break these)

These are the reason the implementation is shaped the way it is:

1. **Arbitrarily long video/audio.** No code path may assume a bounded duration or
   read a whole media file up front.
2. **Resumable transcription.** A run stopped midway (Ctrl-C, crash, kill) resumes
   from where it left off. Progress is checkpointed per chunk to cache JSON, written
   atomically (temp file, then rename).
3. **Audio too big for memory.** Transcribed in chunks; the HTTP request body is
   streamed lazily so a chunk's PCM is never buffered whole in RAM.
4. **Smooth, real progress bar.** The bar reflects *actual* transcription progress
   (parsed from whisper-server's console), never a guess or fake animation.
5. **Video too big for memory.** The exporter seeks to each cut window and decodes
   only those, rendering in capped batches that are joined losslessly.

## Pipeline

- **`supercut.py`** — entry point and orchestration. Resolves tools, extracts 16 kHz
  mono 16-bit PCM audio, transcribes → matches → forced-aligns → builds windows, then
  renders (seeked per-window ffmpeg passes, capped at 100 inputs each) and concatenates
  losslessly. Whisper server and aligner are warmed lazily, so a fully-cached run loads
  neither model.
- **`whisper_server.py`** — keeps one warm `whisper-server` child (model loaded once),
  POSTs audio chunks to `/inference`, and drives the progress bar from its console
  output. Streams request bodies lazily, with a zero-copy fast path for canonical PCM
  WAVs. VAD is always on, with a workaround for whisper.cpp's zero-speech-chunk bug
  (skip the chunk, never abort the run).
- **`forced_align.py`** — re-aligns *only the matched words* with a torchaudio `MMS_FA`
  wav2vec2 CTC aligner (WhisperX approach) for precise cut boundaries. Uses a custom
  random-access PCM reader that reads only the requested span. Also produces acoustic
  embeddings for `--dedup`.
- **`speaker.py`** — on by default (`--all-speakers` to disable). Embeds clips with
  SpeechBrain ECAPA-TDNN, clusters by voice, and keeps only the dominant speaker's
  clips. Memory bounded independently of clip count (subsamples for clustering).
- **`dedup.py`** — optional (`--dedup`). When clips exceed ~120, k-means-clusters the
  acoustic embeddings and keeps one random member per cluster, auto-scaling toward the
  cap. The `X<count>` overlay is renumbered over survivors.

## Caching

All artifacts live under `.transcript_cache/` (always on), written atomically:

- `<key>.json` — resumable transcript + `progress_seconds`.
- `<key>.align.json` — refined `{index: [start, end]}` alignments.
- `<key>.embed.json` — per-clip acoustic embeddings (only with `--dedup`).
- `<key>.spk.json` — per-clip speaker embeddings (unless `--all-speakers`).

Cache keys are **content-independent on purpose** so the cache survives being copied to
another machine: a `.wav` re-extracted with a different ffmpeg build differs
byte-for-byte, so keys hash a stable identity (filename + model name +
output-affecting params) instead of file contents. Perf-only settings (chunk size,
threads, device) are excluded; anything that changes the transcript or alignment is
included.

## CLI reference

| Flag | Default | Notes |
| --- | --- | --- |
| `videos` (positional) | — | source videos, processed in order; audio inferred as `<video>.wav` |
| `-o`, `--output` | `supercut.mp4` | output path |
| `--word` | — | matches the word **and variants** (normalized prefix match) |
| `--pad` | `0.0` | seconds of padding before/after each match |
| `--all-speakers` | off | keep every speaker; by default only the primary speaker's clips are kept |
| `--dedup` | off | drop near-duplicate clips when there are more than ~120 |
| `--model` | **required** | whisper.cpp ggml model |
| `--vad-model` | **required** | Silero VAD ggml model (VAD always on) |
| `--threads` | all CPUs | perf-only; not in cache key |

Everything else (DTW preset, alignment settings, chunk size, cache dir, fonts, ffmpeg
binaries) is auto-resolved or fixed at a sensible default.

## Environment

Developed on **macOS + Metal**; the expensive run happens on a **Linux + CUDA** server.
Code must work on both, and the cache must stay **portable between them** (see cache
keys above). CUDA is used when available; otherwise CPU (MPS is skipped — the CTC
forced-align op has no MPS kernel).
