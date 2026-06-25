# supercut

Build a "supercut" from one or more long videos: find every spoken occurrence of a target
word, cut the precise clip around each one, stamp a running count overlay on it, and
concatenate them all into a single output video.

The headline challenge is **scale**: inputs are multi-hour recordings, so nothing in
the pipeline may load a whole audio or video file into memory, and a transcription
that is interrupted must resume rather than restart.

```
videos ──> extract audio ──> transcribe (whisper.cpp) ──> match word
                                                              │
output <── concat <── cut + overlay (ffmpeg) <── keep primary speaker <── merge windows <── forced-align timestamps
```


## Disclaimer

Extremely vibecoded. I have lost track of the exact code that is in this repo.

## Quick start

```bash
uv run supercut.py day1.mp4 day2.mp4 \
    --word beautiful \
    --model models/ggml-medium.en.bin \
    --vad-model models/ggml-silero-v5.1.2.bin \
    -o supercut.mp4
```

Audio is inferred per video as `<video>.wav` (extracted on first run if missing). The
transcript and alignment results are cached under `.transcript_cache/`, so re-runs —
and resumed runs after a Ctrl-C — skip work that is already done.

## Requirements (hard constraints — do not break these)

These are the reason the implementation is shaped the way it is. Any change must
preserve all five:

1. **Arbitrarily long video/audio.** Inputs can be many hours. No code path may
   assume a bounded duration or read a whole media file up front.
2. **Resumable transcription.** A transcription stopped midway (Ctrl-C, crash, kill)
   must resume from where it left off. Progress is checkpointed per chunk to a cache
   JSON (`progress_seconds`) written atomically (temp file, then rename).
3. **Audio too big for memory (transcribe).** The audio is transcribed in chunks and
   the HTTP request body is streamed lazily — a chunk's PCM is never buffered whole
   in RAM.
4. **Smooth, real progress bar.** The bar must reflect *actual* transcription progress
   (parsed from whisper-server's console: per-word segment end timestamps, or coarse
   percent), never a guess or a fake animation.
5. **Video too big for memory (export).** The exporter must never decode a whole
   multi-hour video. It seeks to each cut window and decodes only those, rendering in
   capped batches that are then joined losslessly.

## Environment

- Developed on **macOS + Metal**; the expensive run happens on a **Linux + CUDA**
  server. Code must work on both, and the cache must be **portable between them**
  (see "Cache keys" below).
- External tools required at runtime:
  - `whisper-server` — the [whisper.cpp](https://github.com/ggerganov/whisper.cpp)
    HTTP server binary, on `PATH` (build target `whisper-server`).
  - `ffmpeg` **with the `drawtext` filter** (i.e. a libfreetype build — e.g. Homebrew
    `ffmpeg-full`, or a distro's full ffmpeg). The count overlay needs it. Resolution
    probes `$FFMPEG`, `PATH`, then known `ffmpeg-full` kegs, and warns if no
    drawtext-capable build is found.
  - `ffprobe` — taken from next to the chosen ffmpeg, then `PATH` / `$FFPROBE`.
  - A whisper.cpp **ggml model** (`--model`, e.g. `ggml-medium.en.bin`) and a
    **Silero VAD ggml model** (`--vad-model`). Both required.
- Python deps (see `pyproject.toml`): `torch`, `torchaudio`, `tqdm`, plus
  `speechbrain` + `scipy` for the primary-speaker filter (the ECAPA-TDNN speaker
  model and its clustering). Python ≥ 3.14. The ECAPA checkpoint
  (`speechbrain/spkrec-ecapa-voxceleb`, ~80 MB) is downloaded and cached on first use.

## Pipeline / module map

### `supercut.py` — orchestration + video cutting (entry point)

`main()` drives the whole run:

1. **Resolve tools** — ffmpeg (drawtext-capable), ffprobe, overlay font, and validate
   the model / VAD model paths.
2. **Ensure audio** — for each video, extract 16 kHz **mono 16-bit PCM** WAV if the
   `.wav` doesn't exist (`extract_audio`). This canonical format is what enables the
   zero-copy transcription path and the windowed WAV reader.
3. **Lazy warm server / aligner** — a single `WhisperServer` child and a single
   `Aligner` are created *only on first actual use* (kept in one-element "box" lists),
   so a fully-cached run loads neither the whisper model nor the alignment model. The
   server is torn down in `finally`.
4. **Per video**: `transcribe_words` → `match_indices` → `cached_refine` (forced
   alignment) → `build_windows`.
5. **Render** — `cut_video_part` renders each batch of windows in one ffmpeg encode
   pass; `concat_clips` joins the parts losslessly with the concat demuxer.

Key functions:

- `transcribe_words` — transcribes one audio file into absolute-time word tuples
  `(start, end, text)`, **resumable and cached**. The whole transcript lives in one
  JSON that also records `progress_seconds`; a re-run fast-forwards to that point and
  transcribes only the remainder, in fixed 20-minute segments
  (`DEFAULT_CHUNK_MINUTES`). Each chunk reads a small overlap (`CHUNK_OVERLAP_SECONDS = 3`) on
  both sides and keeps only words whose **start** falls in its owned region, so a word
  straddling a boundary is captured whole, exactly once. After each chunk the
  transcript + progress is re-saved atomically.
- `build_windows` — pads each match by `--pad`, then merges overlapping/touching
  windows so footage never plays twice; `count` records how many occurrences merged
  into a window (the overlay counter advances by that much).
- `cut_video_part` — **the memory-safe exporter**. Each window is a separate seeked
  input (`-ss START -t LEN -i video`) so ffmpeg decodes *only* the windows, never the
  whole file. Per-window count overlay via `drawtext`, joined with the `concat`
  filter, one decode+encode pass. The filtergraph is written to a script file
  (`-/filter_complex`) to dodge command-line length limits. Clips share identical
  encoding settings (`VIDEO_CODEC`/`AUDIO_CODEC`) so parts concat with `-c copy`.
- `RENDER_BATCH = 100` — caps seeked inputs per ffmpeg pass (ffmpeg opens every
  input's demuxer up front, so an unbounded run would exhaust memory). A batch never
  crosses a video boundary.
- `_run_ffmpeg_progress` — drives the render bar from ffmpeg's `-progress pipe:1`
  `out_time_us` stream (real output time), not a guess.
- Cache keys (`transcript_key`, `align_cache_key`) — see "Cache keys" below.

### `whisper_server.py` — warm whisper.cpp child + chunk transcription

`WhisperServer` launches `whisper-server` once (model loaded a single time), keeps it
warm across every chunk and file of the run, POSTs audio chunks to its `/inference`
endpoint, and tears it down on `stop()`. Because the server is our own child, no IPC
rendezvous (registry/lock/progress file) is needed.

- **Console-driven progress** — the server runs under a PTY; a background thread tails
  its console, and `parse_console_line` turns each line into a progress event:
  per-word segment end timestamps (`[hh:mm:ss.mmm --> ...]`, fine) take priority over
  the coarse `progress = NN%` signal. `transcribe` drains this queue to advance the
  shared bar while its POST is in flight. (Requirement 4.) `start()` tries the `-pr`
  realtime-print flag and falls back to coarse percent if the build rejects it.
- **Lazy, no-copy request bodies** — `_StreamingBody` is a `read()`-able body that is
  just a list of in-memory byte blobs and `(path, offset, length)` file ranges, read
  in `read()`-sized pieces. Two shapes use it (Requirement 3):
  - *Zero-copy fast path*: when the source WAV is canonical PCM (s16le/mono/16k —
    exactly what `extract_audio` produces), `probe_canonical_wav` + `wav_slice_bytes`
    locate the byte range for `[start, end)` and we stream a synthesized 44-byte WAV
    header + that byte range straight from the source file. No temp file, no ffmpeg.
  - *Fallback*: any other WAV is sliced into a bounded `chunk.wav` by ffmpeg
    (`make_chunk`) and streamed as-is.
  - `content_length` is computed exactly so urllib streams without buffering.
    ⚠️ `_StreamingBody.read()` with **no size arg** would load the whole body into
    RAM; this is safe only because `http.client` always passes a block size when
    uploading a file-like object. Don't call it argument-less, and don't "simplify" it
    into something that materializes the body.
- **Schema tolerance** — `to_segments` normalizes the response across whisper.cpp
  builds (`offsets` ms / `start`+`end` secs / `t0`+`t1` centisecs) to
  `{offsets:{from,to}, text}` in ms.
- **VAD always on, with a known-bug workaround** — VAD (`--vad`) skips non-speech, a
  big speedup on long recordings. whisper.cpp 1.9.1 mishandles a chunk with zero
  speech segments: depending on the build it segfaults (process dies) or returns
  HTTP 500. On a request failure, `transcribe` **never aborts the whole run** — it
  skips the chunk (treats it as empty), logs it as benign if the console shows the
  no-speech marker, and only respawns the server (`_restart`) if the process actually
  died. Because progress is saved per chunk, a skipped region isn't retried on resume.
- **Ctrl-C friendliness** — the POST runs on a `daemon=True` thread so Ctrl-C exits
  immediately instead of blocking on an in-flight request (the server only replies at
  the end of a chunk).

### `forced_align.py` — sharpen the cut timestamps

whisper.cpp's word timestamps (even with DTW) are only approximate, which makes clips
clip the target word or trail into silence. `Aligner.refine` re-aligns **only the
matched words** with a torchaudio `MMS_FA` wav2vec2 CTC phoneme aligner (the WhisperX
approach): for each match it aligns a small window of surrounding words to that audio
span and reads off the target word's precise boundaries. Transcription stays on
whisper.cpp; this only refines timestamps we actually cut on.

- `_WavReader` — **random-access PCM reader that reads only the requested span.**
  Deliberately avoids `torchaudio.load`, whose torchcodec backend decodes the *entire*
  file even for a windowed request (a single 3 s read of a 15-hour file spikes RAM
  into the multi-GB range and gets OOM-killed). Seeks in the PCM stream and reads just
  the window's frames — O(window) memory. (Requirement 1/3.)
- `_plan_one` — builds each word's context window (`ALIGN_CONTEXT = 4` neighbors per
  side, `ALIGN_MARGIN = 0.25` s of padding); if neighbors are far away (long
  silences push the window past `_MAX_WINDOW_SECONDS = 15`), it aligns the target word
  alone in a tight window.
- Batched inference — windows are sorted by length and padded into batches of
  `_ALIGN_BATCH = 16`. The `MMS_FA` wrapper's forward isn't batch-safe (normalizes
  across the whole tensor, hard-codes batch=1 for `<star>`), so `_emit` drives the
  inner model directly and replicates the three post-steps (per-row layer-norm,
  log-softmax, star token) batch-correctly with a length mask.
- `pick_device` — CPU by default (the CTC forced-align op has no MPS kernel and the
  windows are tiny), CUDA if available. Device is perf-only and never affects results
  or the cache.
- `embed_windows` — **acoustic embedding for similarity-dedup.** Reads each clip's
  span with the same memory-safe `_WavReader`, runs it through the wav2vec2 encoder we
  already load, mean-pools the last layer over time and L2-normalizes it, so clips
  that sound alike sit close on the unit sphere. Batched like alignment. Only invoked
  when `--dedup` is set.

### `speaker.py` — keep only the primary speaker's clips

The target word is often spoken by several people, but usually only one person
dominates the recording. This pass (**on by default**, disabled with `--all-speakers`)
runs **after** all windows are built and **before** dedup, globally across every video,
and keeps only the clips of the dominant speaker.

- `SpeakerEmbedder` — loads SpeechBrain **ECAPA-TDNN** (`spkrec-ecapa-voxceleb`) once,
  lazily, like `Aligner`. It embeds *who* is talking (a speaker-verification model),
  unlike the wav2vec2 content embeddings used for dedup, which encode *what* is said.
  `embed_windows` reads each clip's audio with the same memory-safe `_WavReader`
  (windowed, never the whole file), widened by `SPEAKER_WINDOW_PAD = 1 s` on each side
  (a single word is thin for speaker ID) and capped at `SPEAKER_MAX_SECONDS = 8`, then
  embeds in batches and L2-normalizes. Device is CUDA if available, else CPU (skip MPS).
- `select_primary` — **clustering with memory bounded independently of the clip count**
  (Requirement 1: clip count grows with input length). It average-linkage agglomerative-
  clusters at most a random subsample (`SPEAKER_CLUSTER_SAMPLE_CAP = 2000`) by cosine
  distance (`SPEAKER_DISTANCE_THRESHOLD = 0.7`, a tuned constant, not a CLI knob),
  builds one centroid per voice, picks the largest cluster as primary, then assigns
  *every* clip to its nearest centroid in batches and keeps those nearest the primary.
- Lazy + cached like dedup: the speaker model loads **only on a cache miss**, so an
  opted-out (`--all-speakers`), fully-cached, or no-match run never loads it. Per-clip
  embeddings are cached (`<key>.spk.json`); the clustering/selection is recomputed each
  run (cheap), so the threshold isn't in the cache key. It only shrinks the global
  window list, so transcription resume, the streaming body, and the exporter are
  untouched. Skipped when fewer than two clips.

### `dedup.py` — drop acoustically near-duplicate clips

Optional pass (enabled by `--dedup`) that runs **after** all windows are built and
**before** rendering, globally across every video. It only kicks in when the total clip
count exceeds `DEFAULT_DEDUP_MAX` (120) — at or below the cap every clip is kept and the
pass is skipped entirely, so no embedding model is loaded and no clip audio is read.
When it does run, `select_survivors` takes one L2-normalized embedding per clip (from
`Aligner.embed_windows`), clusters them with k-means into `min(N, DEFAULT_DEDUP_MAX)`
groups, and keeps **one random member per cluster**. The output therefore auto-scales
toward the cap: the more clips there are, the bigger each cluster, with no knob to tune.
k-means may leave clusters empty, so the result is *at most* the cap — a soft target, not
an exact count. Pure `torch`, no new deps.

- Selection is **intentionally random and never cached** — re-running reshuffles which
  clip represents each cluster. Only the embeddings are cached (`<key>.embed.json`, via
  `cached_embed`/`embed_cache_key`), since they're the expensive part; the cluster cap
  is *not* in the embedding key, so the embeddings stay valid regardless.
- It only shrinks the global window list, so transcription resume, the streaming request
  body, and the seeked/batched exporter are all untouched. With dedup on, the `X<count>`
  overlay is renumbered `1..N` over surviving clips (the final number is how many clips
  the viewer actually sees).

## Caching

Three cache artifacts live under `.transcript_cache/` (caching is always on):

- `<key>.json` — the resumable transcript (`transcription`, `progress_seconds`,
  `duration`).
- `<key>.align.json` — refined `{index: [start, end]}` alignment results.
- `<key>.embed.json` — per-clip acoustic embeddings (`count`, `embeddings`) for
  similarity-dedup, only when `--dedup` is used. Clustering and the random
  representative pick are recomputed each run, not cached.
- `<key>.spk.json` — per-clip speaker embeddings (`count`, `embeddings`) for the
  primary-speaker filter, unless `--all-speakers` is set. Clustering/selection is
  recomputed each run, not cached.

All are written atomically via `_write_json_atomic` (write a `.partial` sibling, then
`os.replace`), which is what makes mid-run interruption safe.

### Cache keys — keep them machine-portable

Keys are **content-independent on purpose** so the cache survives being copied to the
CUDA server. A `.wav` re-extracted with a slightly different ffmpeg build differs
byte-for-byte, so a content hash would miss after copying. Instead keys hash a stable
identity (`_hash_key`):

- transcript: `audio filename + model name + output-affecting params`.
- alignment: the same, plus `tx=<params>`, `word=<normalized>`, alignment
  context/margin, and an `align=mms_fa` tag (bump it if the alignment model/approach
  changes).
- embeddings: the alignment identity plus `pad=<--pad>` (it shifts the clip window
  that gets embedded) and an `embed=w2v2_meanpool` tag. The cluster cap is not in the
  key (clustering is recomputed each run), so the embeddings stay valid regardless.
- speaker embeddings: the same identity as the dedup embeddings plus the speaker window
  pad (`spkpad=`) and an `spk=ecapa` tag (bump it if the speaker model changes). The
  clustering threshold is not in the key (recomputed each run).

Deliberately **excluded** from keys: chunk size (only a progress-checkpoint
granularity, not what's cached), thread count, and the torch device (all perf-only).
The derived DTW preset, VAD, and decoding settings *are* in the key because they change
the transcript.

## CLI reference

| Flag | Default | Notes |
| --- | --- | --- |
| `videos` (positional) | — | one or more source videos, processed in order; audio is inferred per video as `<video>.wav` (extracted if missing) |
| `-o`, `--output` | `supercut.mp4` | output path |
| `--word` | - | matches the word **and variants** (normalized prefix match) |
| `--pad` | `0.0` | seconds of padding before/after each match |
| `--all-speakers` | off | keep every speaker's clips. By **default** only the primary speaker's clips are kept (clips clustered by voice, largest cluster wins) |
| `--dedup` | off | drop acoustically near-duplicate clips when there are more than ~120; auto-scales to land around that |
| `--model` | **required** | whisper.cpp ggml model |
| `--vad-model` | **required** | Silero VAD ggml model (VAD is always on) |
| `--threads` | all CPUs | perf-only; not in cache key |

Everything else (DTW preset, alignment device/context/margin, transcription chunk
size, cache dir, fonts, the ffmpeg/ffprobe binaries) is auto-resolved or fixed at a
sensible default — see the constants at the top of `supercut.py`. The cache is always
on (`.transcript_cache/`) and temporary clips are always cleaned up.

## Notes for future changes

- This is intentionally a small set of dependency-light scripts (stdlib + torch +
  tqdm, plus speechbrain + scipy for the speaker filter); prefer keeping it that way
  over pulling in heavyweight frameworks.
- Before changing transcription chunking, the streaming request body, the windowed
  WAV reader, the seeked exporter, or the progress plumbing, re-read the five
  Requirements above — each of those pieces exists to satisfy one of them.
- The repo is run by the maintainer directly; there is no automated test suite. Verify
  changes by running on real footage.
