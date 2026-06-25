import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from tqdm import tqdm

import speaker
from forced_align import Aligner
from whisper_server import WhisperServer, probe_canonical_wav, wav_slice_bytes

# Name of the whisper.cpp server binary (resolved on PATH or the local checkout).
WHISPER_SERVER = "whisper-server"

# Some package managers keep a full ffmpeg build (with libfreetype, so the
# drawtext overlay works) in its own keg/prefix rather than on PATH. Probe these
# as fallbacks. Harmless if they don't exist.
FFMPEG_FULL_BINS = (
    Path("/opt/homebrew/opt/ffmpeg-full/bin"),  # macOS Homebrew (Apple Silicon)
    Path("/usr/local/opt/ffmpeg-full/bin"),  # macOS Homebrew (Intel)
)

# Audio is transcribed in fixed-length segments, each cached independently, so an
# interrupted job resumes at the next un-transcribed segment. The persistent
# whisper daemon keeps the model warm across segments, so smaller segments no
# longer cost a model reload -- the default is kept small for fine resume
# granularity (a Ctrl-C loses at most one segment) and quick recovery, accepting
# a tiny chance that a word split exactly on a segment boundary is missed.
DEFAULT_CHUNK_MINUTES = 20  # minutes (warm server: bigger = fewer round-trips)
MAX_CHUNK_SECONDS = 5 * 3600  # hard ceiling on a single segment

# Each chunk reads this many extra seconds on both sides of its owned region so a
# word straddling a chunk boundary is transcribed whole by the chunk that owns
# it; words are then de-duplicated by ownership of their start time. Must exceed
# the longest single word (segments are one word each), so a few seconds is ample.
CHUNK_OVERLAP_SECONDS = 3.0

# Count overlay (top-left): white text, a couple of big lines. The font is found
# at runtime via fontconfig (fc-match) with these common paths as a fallback,
# covering both Linux and macOS; the first that exists is used (override --font).
FONT_CANDIDATES = (
    # Linux (Debian/Ubuntu, Fedora, Arch) common locations.
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/gnu-free/FreeSans.ttf",
    # macOS system fonts.
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
)
OVERLAY_FONTSIZE = 72
OVERLAY_MARGIN = 25  # px from the top-left corner

# Encoding settings shared by every clip so they can be concatenated with -c copy.
VIDEO_CODEC = [
    "-c:v",
    "libx264",
    "-preset",
    "fast",
    "-crf",
    "18",
    "-pix_fmt",
    "yuv420p",
]
AUDIO_CODEC = ["-c:a", "aac", "-b:a", "192k"]

# Clips are rendered in passes of at most this many at once. Each clip is a
# separate seeked ffmpeg input, and ffmpeg opens every input's demuxer/decoder
# up front, so an unbounded run (a common word across many hours) would exhaust
# memory. Capping inputs per pass bounds peak memory; the parts are then joined
# losslessly with the concat demuxer (-c copy), which is cheap.
RENDER_BATCH = 100

# Default soft cap on the number of clips in the output when --dedup is on. Inputs
# with fewer than this keep every clip; longer ones auto-scale the clustering to land
# around it. A rule-of-thumb watchable length, not an exact target.
DEFAULT_DEDUP_MAX = 120

# Forced-alignment window settings (no longer CLI flags -- the defaults are good).
# They are part of the alignment/embedding cache keys, so changing them invalidates
# those caches.
ALIGN_CONTEXT = 4  # neighbor words on each side used as alignment context
ALIGN_MARGIN = 0.25  # seconds of audio margin around the alignment window

# Cached transcripts/alignments/embeddings live here; caching is always on.
CACHE_DIR = Path(".transcript_cache")


def die(msg: str, code: int = 1) -> "None":
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    """Run a command, surfacing stderr on failure."""
    proc = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        die(f"command failed ({proc.returncode}): {' '.join(cmd[:4])} ...")
    return proc


def media_duration(ffprobe: str, path: Path) -> float:
    """Return the duration of a media file in seconds."""
    out = run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    return float(out.stdout.strip())


def extract_audio(ffmpeg: str, video: Path, dest: Path) -> None:
    """Extract 16 kHz mono PCM WAV from a video (the format whisper.cpp wants)."""
    print(f"extracting audio from {video.name} -> {dest.name} ...", file=sys.stderr)
    run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(video),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(dest),
        ]
    )


def make_chunk(
    ffmpeg: str, audio: Path, start: float, length: float, dest: Path
) -> Path:
    """Copy a [start, start+length) slice of `audio` to `dest` (sample-accurate WAV)."""
    run(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(audio),
            "-t",
            f"{length:.3f}",
            "-c",
            "copy",
            str(dest),
        ]
    )
    return dest


def _fontconfig_font() -> str | None:
    """Ask fontconfig (Linux/macOS-with-fc) for a sans-serif font file path."""
    fc_match = shutil.which("fc-match")
    if not fc_match:
        return None
    try:
        out = subprocess.run(
            [fc_match, "-f", "%{file}", "sans-serif"],
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    path = out.stdout.strip()
    return path if path and Path(path).is_file() else None


def resolve_font(explicit: str | None) -> str:
    """Pick a usable font file for the overlay (cross-platform)."""
    if explicit:
        if not Path(explicit).is_file():
            die(f"font file not found: {explicit}")
        return explicit
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    fc = _fontconfig_font()
    if fc:
        return fc
    die("no overlay font found; pass one with --font /path/to/font.ttf")


def _resolve_exe(name: str, explicit: str | None, env_var: str) -> list[str]:
    """Ordered, de-duplicated list of existing paths for an executable."""
    keg_paths = [str(d / name) for d in FFMPEG_FULL_BINS if (d / name).is_file()]
    candidates = [
        explicit,
        os.environ.get(env_var),
        shutil.which(name),
        *keg_paths,
    ]
    resolved: list[str] = []
    for c in candidates:
        if not c:
            continue
        path = c if Path(c).is_file() else shutil.which(c)
        if path and path not in resolved:
            resolved.append(path)
    return resolved


def _has_drawtext(ffmpeg: str) -> bool:
    """True if this ffmpeg build includes the drawtext filter (needs libfreetype)."""
    try:
        out = subprocess.run(
            [ffmpeg, "-hide_banner", "-filters"], capture_output=True, text=True
        )
    except OSError:
        return False
    return bool(re.search(r"\bdrawtext\b", out.stdout))


def resolve_ffmpeg(explicit: str | None) -> str:
    """Find an ffmpeg that has drawtext (the overlay needs it); fall back loudly."""
    candidates = _resolve_exe("ffmpeg", explicit, "FFMPEG")
    if not candidates:
        die("ffmpeg not found; install it or pass --ffmpeg")
    for path in candidates:
        if _has_drawtext(path):
            return path
    print(
        f"warning: no ffmpeg with the drawtext filter found (needs a libfreetype "
        f"build, e.g. Homebrew ffmpeg-full or a distro's full ffmpeg package); the "
        f"overlay will fail. Using {candidates[0]}. Pass --ffmpeg to point at a "
        f"freetype build.",
        file=sys.stderr,
    )
    return candidates[0]


def resolve_ffprobe(explicit: str | None, ffmpeg: str) -> str:
    """Find ffprobe, preferring the one next to the chosen ffmpeg."""
    sibling = Path(ffmpeg).parent / "ffprobe"
    candidates = _resolve_exe("ffprobe", explicit, "FFPROBE")
    if sibling.is_file():
        candidates = [str(sibling)] + [c for c in candidates if c != str(sibling)]
    if not candidates:
        die("ffprobe not found; install it or pass --ffprobe")
    return candidates[0]


# Treat the transcript as complete when within this many seconds of the end, so a
# trailing sliver of audio doesn't trigger another transcription pass.
TRANSCRIPT_DONE_EPS = 1.0


def _hash_key(parts: list[str]) -> str:
    """A short, stable cache key from a list of identity parts."""
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]


def _write_json_atomic(path: Path, data) -> None:
    """Write `data` as JSON to `path` atomically (temp sibling, then rename)."""
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def transcript_key(orig_audio: Path, model: str, params_sig: str) -> str:
    """Key for an audio file's transcript -- independent of chunking settings.

    Keyed on the audio's filename (stable across machines even if the .wav is
    re-extracted with a slightly different ffmpeg build), the model, and the
    output-affecting transcription params. Chunk size is deliberately *not* part
    of the key: chunks are only how we checkpoint progress, not what we cache.
    """
    return _hash_key([orig_audio.name, Path(model).name, f"params={params_sig}"])


def _write_transcript(
    path: Path, segments: list[dict], progress: float, duration: float
) -> None:
    """Atomically write the running transcript + how far it has progressed."""
    _write_json_atomic(
        path,
        {
            "transcription": segments,
            "progress_seconds": progress,
            "duration": duration,
        },
    )


def transcribe_words(
    make_server,
    model: str,
    orig_audio: Path,
    workdir: Path,
    cache_dir: Path | None,
    ffmpeg: str,
    ffprobe: str,
    chunk_seconds: int,
    params_sig: str,
) -> list[tuple[float, float, str]]:
    """Transcribe one audio file into absolute-time words, with resumable caching.

    The whole transcript lives in a single cached JSON that also records how many
    seconds have been transcribed so far. On a re-run we load it, fast-forward to
    that point, and transcribe only the remaining audio (in chunks of
    ``chunk_seconds``, appending and re-saving after each so an interruption only
    loses the in-progress chunk). A fully-transcribed file does no work at all.

    Chunks read a small overlap on each side (``CHUNK_OVERLAP_SECONDS``) and keep
    only the words whose start falls in the chunk's owned region, so a word
    straddling a chunk boundary is still captured whole, exactly once.
    """
    duration = media_duration(ffprobe, orig_audio)

    cache_path: Path | None = None
    segments: list[dict] = []
    progress = 0.0
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{transcript_key(orig_audio, model, params_sig)}.json"
        if cache_path.is_file():
            data = json.loads(cache_path.read_text())
            segments = data.get("transcription", [])
            progress = float(data.get("progress_seconds", 0.0))

    if duration - progress > TRANSCRIPT_DONE_EPS:
        if progress > 0:
            print(
                f"resuming {orig_audio.name} from {progress / 60:.1f}m "
                f"({progress / duration * 100:.0f}% already transcribed) ...",
                file=sys.stderr,
            )
        server = make_server()  # start (load model) before opening the bar
        # Canonical PCM (s16le/mono/16k) can be byte-sliced with no ffmpeg/temp
        # copy; otherwise fall back to ffmpeg make_chunk per chunk.
        canonical = probe_canonical_wav(orig_audio)
        # One progress bar per audio file; chunks advance it transparently.
        total = max(1, math.ceil(duration))
        with tqdm(
            total=total, desc=f"transcribing {orig_audio.name}", unit="s", leave=True
        ) as bar:
            if int(progress) > 0:
                bar.update(min(total, int(progress)))
            pos = progress
            while duration - pos > TRANSCRIPT_DONE_EPS:
                # This chunk *owns* [pos, owned_end); it reads a margin on each
                # side so boundary-straddling words come through whole, then keeps
                # only the words whose start lands in its owned region (dedup).
                owned_end = min(pos + float(chunk_seconds), duration)
                read_start = max(0.0, pos - CHUNK_OVERLAP_SECONDS)
                read_end = min(duration, owned_end + CHUNK_OVERLAP_SECONDS)
                read_len = read_end - read_start
                if canonical is not None:
                    offset, length = wav_slice_bytes(canonical, read_start, read_end)
                    chunk_segs = server.transcribe(
                        bar,
                        read_start,
                        read_len,
                        byte_range=(orig_audio, offset, length),
                    )
                else:
                    if read_start == 0.0 and read_end >= duration - TRANSCRIPT_DONE_EPS:
                        chunk = orig_audio  # whole file in one read; skip the copy
                    else:
                        chunk = make_chunk(
                            ffmpeg,
                            orig_audio,
                            read_start,
                            read_len,
                            workdir / "chunk.wav",
                        )
                    chunk_segs = server.transcribe(
                        bar, read_start, read_len, chunk_file=chunk
                    )
                shift_ms = int(round(read_start * 1000))
                owned_from_ms = int(round(pos * 1000))
                owned_to_ms = int(round(owned_end * 1000))
                for seg in chunk_segs:
                    off = seg["offsets"]
                    abs_from = off["from"] + shift_ms
                    if not (owned_from_ms <= abs_from < owned_to_ms):
                        continue  # owned by an adjacent chunk; skip to avoid dupes
                    segments.append(
                        {
                            "offsets": {"from": abs_from, "to": off["to"] + shift_ms},
                            "text": seg["text"],
                        }
                    )
                pos = owned_end
                progress = pos
                if cache_path is not None:
                    _write_transcript(cache_path, segments, progress, duration)
            if bar.n < total:
                bar.update(total - bar.n)
    elif cache_path is not None:
        print(f"using cached transcript: {cache_path}", file=sys.stderr)

    words: list[tuple[float, float, str]] = []
    for seg in segments:
        start = seg["offsets"]["from"] / 1000.0
        end = seg["offsets"]["to"] / 1000.0
        if end > start:  # drop zero/negative-duration segments
            words.append((start, end, seg["text"].strip()))
    return words


def normalize(text: str) -> str:
    """Lowercase and strip surrounding punctuation/whitespace."""
    return re.sub(r"[^a-z0-9']", "", text.lower().strip())


def match_indices(words: list[tuple[float, float, str]], word: str) -> list[int]:
    """Indices of words whose normalized form starts with `word` (matches variants)."""
    target = normalize(word)
    return [i for i, (_s, _e, t) in enumerate(words) if normalize(t).startswith(target)]


def align_cache_key(
    audio: Path, model: str, params_sig: str, word: str, context: int, margin: float
) -> str:
    """Key for a video's alignment results, surviving across runs and machines.

    Keyed on the same stable identity as `transcript_key` -- the audio's filename
    and the model -- rather than the .wav's bytes: a re-extracted .wav differs
    byte-for-byte across ffmpeg builds, so a content hash here would miss after
    copying the cache to another machine. Refined timestamps also depend on the
    transcript that produced the matched words (so the transcription params_sig),
    which word we match, and the alignment window settings -- but not the device
    (perf-only, results match).
    """
    return _hash_key(
        [
            audio.name,
            Path(model).name,
            f"tx={params_sig}",
            f"word={normalize(word)}",
            f"ctx={context}",
            f"margin={margin}",
            "align=mms_fa",  # bump if the alignment model/approach changes
        ]
    )


def cached_refine(
    make_aligner,
    audio: Path,
    words: list[tuple[float, float, str]],
    indices: list[int],
    scratch_dir: Path,
    cache_dir: Path | None,
    key: str | None,
    desc: str,
) -> dict[int, tuple[float, float]]:
    """Forced-align matched words, reusing cached results when inputs are unchanged.

    `make_aligner` is a zero-arg callable returning an Aligner; it is only invoked
    on a cache miss, so a fully-cached run never loads the alignment model. The
    result is published atomically (write-temp-then-rename).
    """
    if cache_dir is not None and key is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / f"{key}.align.json"
        if cached.is_file():
            data = json.loads(cached.read_text())
            print(f"using cached alignment: {cached}", file=sys.stderr)
            return {int(k): (v[0], v[1]) for k, v in data.items()}

    refined = make_aligner().refine(audio, words, indices, scratch_dir, desc=desc)

    if cache_dir is not None and key is not None:
        out_path = cache_dir / f"{key}.align.json"
        _write_json_atomic(out_path, {str(k): [s, e] for k, (s, e) in refined.items()})
        print(f"cached alignment: {out_path}", file=sys.stderr)
    return refined


def embed_cache_key(
    audio: Path,
    model: str,
    params_sig: str,
    word: str,
    context: int,
    margin: float,
    pad: float,
) -> str:
    """Key for a video's per-clip acoustic embeddings (similarity-dedup).

    Same machine-portable identity as `align_cache_key` -- the clips are the aligned
    matched words -- plus `--pad`, which changes the clip window boundaries (and so
    the audio that gets embedded). `--dedup-strength` is deliberately *not* here:
    clustering/selection are cheap and recomputed every run, so retuning strength
    reuses the embeddings. The `embed=` tag is bumped if the embedding changes.
    """
    return _hash_key(
        [
            audio.name,
            Path(model).name,
            f"tx={params_sig}",
            f"word={normalize(word)}",
            f"ctx={context}",
            f"margin={margin}",
            f"pad={pad}",
            "embed=w2v2_meanpool",
        ]
    )


def cached_embed(
    make_aligner,
    audio: Path,
    windows: list[tuple[float, float, int]],
    cache_dir: Path | None,
    key: str | None,
    desc: str,
):
    """Embed each clip's audio, reusing cached embeddings when inputs are unchanged.

    Returns an ``[N, D]`` tensor (cache miss) or the equivalent nested list (cache
    hit) -- both are accepted by `dedup.select_survivors`. On a hit the alignment
    model is never loaded. Published atomically (write-temp-then-rename). The cached
    `count` guards against a stale file whose window count no longer matches.
    """
    if cache_dir is not None and key is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / f"{key}.embed.json"
        if cached.is_file():
            data = json.loads(cached.read_text())
            if data.get("count") == len(windows):
                print(f"using cached embeddings: {cached}", file=sys.stderr)
                return data["embeddings"]

    embeds = make_aligner().embed_windows(audio, windows, desc=desc)

    if cache_dir is not None and key is not None:
        out_path = cache_dir / f"{key}.embed.json"
        _write_json_atomic(
            out_path,
            {"count": len(windows), "embeddings": embeds.detach().cpu().tolist()},
        )
        print(f"cached embeddings: {out_path}", file=sys.stderr)
    return embeds


def speaker_embed_cache_key(
    audio: Path,
    model: str,
    params_sig: str,
    word: str,
    context: int,
    margin: float,
    pad: float,
) -> str:
    """Key for a video's per-clip speaker embeddings (primary-speaker filter).

    Same machine-portable identity as `embed_cache_key` -- the clips are the aligned
    matched words, padded by `--pad` -- plus the embed-only speaker window pad (which
    widens the audio read for the speaker model) and an `spk=ecapa` tag bumped if the
    speaker model changes. The clustering threshold is deliberately *not* here:
    clustering is cheap and recomputed every run, so retuning it reuses the embeddings.
    """
    return _hash_key(
        [
            audio.name,
            Path(model).name,
            f"tx={params_sig}",
            f"word={normalize(word)}",
            f"ctx={context}",
            f"margin={margin}",
            f"pad={pad}",
            f"spkpad={speaker.SPEAKER_WINDOW_PAD}",
            "spk=ecapa",
        ]
    )


def cached_speaker_embed(
    make_speaker,
    audio: Path,
    windows: list[tuple[float, float, int]],
    cache_dir: Path | None,
    key: str | None,
    desc: str,
):
    """Embed each clip's voice, reusing cached embeddings when inputs are unchanged.

    Mirrors `cached_embed`: returns an ``[N, D]`` tensor (miss) or the equivalent
    nested list (hit), both accepted by `speaker.select_primary`. On a hit the speaker
    model is never loaded. Published atomically; the cached `count` guards a stale file
    whose window count no longer matches.
    """
    if cache_dir is not None and key is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / f"{key}.spk.json"
        if cached.is_file():
            data = json.loads(cached.read_text())
            if data.get("count") == len(windows):
                print(f"using cached speaker embeddings: {cached}", file=sys.stderr)
                return data["embeddings"]

    embeds = make_speaker().embed_windows(audio, windows, desc=desc)

    if cache_dir is not None and key is not None:
        out_path = cache_dir / f"{key}.spk.json"
        _write_json_atomic(
            out_path,
            {"count": len(windows), "embeddings": embeds.detach().cpu().tolist()},
        )
        print(f"cached speaker embeddings: {out_path}", file=sys.stderr)
    return embeds


def build_windows(
    matches: list[tuple[float, float, str]], pad: float
) -> list[tuple[float, float, int]]:
    """Pad each match, then merge any windows that overlap or touch.

    Returns a sorted list of non-overlapping (start, end, count) windows so the
    supercut never plays the same span of footage twice. `count` is how many word
    occurrences were merged into the window, so a clip holding "word word" advances
    the counter by two.
    """
    windows = sorted(
        (max(0.0, start - pad), end + pad + (random.random() * 0.1))
        for start, end, _ in matches
    )
    merged: list[tuple[float, float, int]] = []
    for start, end in windows:
        if merged and start <= merged[-1][1]:
            prev_start, prev_end, prev_count = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end), prev_count + 1)
        else:
            merged.append((start, end, 1))
    return merged


def _escape_drawtext(text: str) -> str:
    """Escape text for use inside an ffmpeg drawtext filter value."""
    return text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def overlay_filter(word: str, count: int, font: str) -> str:
    """Two stacked white drawtext lines in the top-left: the word, then X<count>."""
    line2_y = OVERLAY_MARGIN + OVERLAY_FONTSIZE + 10
    common = (
        f"fontfile='{font}':fontcolor=white:fontsize={OVERLAY_FONTSIZE}"
        f":borderw=3:bordercolor=black:x={OVERLAY_MARGIN}"
    )
    return (
        f"drawtext={common}:y={OVERLAY_MARGIN}:text='{_escape_drawtext(word)}',"
        f"drawtext={common}:y={line2_y}:text='X{count}'"
    )


def _run_ffmpeg_progress(cmd: list[str], bar, base: float, span: float) -> None:
    """Run ffmpeg, advancing `bar` from `base` toward `base + span` (output seconds).

    Reads ffmpeg's ``-progress pipe:1`` key=value stream (``out_time_us`` is the
    output time written so far) instead of guessing. stderr is captured and only
    surfaced on failure.
    """
    end_target = math.ceil(base + span)
    with tempfile.TemporaryFile("w+b") as errf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith(("out_time_us=", "out_time_ms=")):
                try:
                    cur = (
                        int(line.split("=", 1)[1]) / 1_000_000
                    )  # value is microseconds
                except ValueError:
                    continue
                # Advance in whole seconds so the bar shows rounded integers.
                target = min(math.ceil(base + min(cur, span)), end_target)
                if target > bar.n:
                    bar.update(target - bar.n)
        proc.wait()
        if proc.returncode != 0:
            errf.seek(0)
            sys.stderr.write(errf.read().decode("utf-8", "replace"))
            die(f"command failed ({proc.returncode}): {' '.join(cmd[:4])} ...")
    if end_target > bar.n:  # ensure the bar lands exactly on this part's end
        bar.update(end_target - bar.n)


def _seek_inputs(video: Path, windows: list[tuple[float, float, int]]) -> list[str]:
    """One seeked ``-i`` per window so ffmpeg decodes only the windows, not the file.

    ``-ss START`` *before* ``-i`` seeks to the keyframe at/before START (cheap) and
    modern ffmpeg then decodes forward to the exact frame, so cuts stay accurate
    while the decoder never touches the rest of a multi-hour source. The whole-file
    ``trim`` approach, by contrast, decodes every frame of the input -- ruinous when
    a 15-hour recording yields three minutes of output.
    """
    args: list[str] = []
    for start, end, _count in windows:
        args += [
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{max(0.001, end - start):.3f}",
            "-i",
            str(video),
        ]
    return args


def cut_video_part(
    ffmpeg: str,
    video: Path,
    windows: list[tuple[float, float, int]],
    labels: list[int],
    word: str,
    font: str,
    dest: Path,
    workdir: Path,
    bar,
    base: float,
    span: float,
) -> None:
    """Render all of one video's clips in a single encode pass.

    Each window is a separate seeked input (so only the windows are decoded, not
    the whole multi-hour file); each gets its own count overlay and the segments
    are rejoined with the ``concat`` filter, decoded and encoded once. The
    filtergraph is written to a script file so it can't blow the command-line
    length limit.

    ``labels[i]`` is the (cumulative) number drawn on clip i, so the X<n> overlay
    counts word occurrences and stays continuous across videos. Progress is
    reported into the shared `bar`, offset by `base` output seconds over `span`.
    """
    n = len(windows)
    # Each seeked input starts near PTS 0; setpts/asetpts pin it so concat gets
    # clean, contiguous timestamps. Overlay the count, then concat all segments.
    chains: list[str] = []
    concat_inputs = []
    for i in range(n):
        chains.append(
            f"[{i}:v]setpts=PTS-STARTPTS,{overlay_filter(word, labels[i], font)}[ov{i}]"
        )
        chains.append(f"[{i}:a]asetpts=PTS-STARTPTS[oa{i}]")
        concat_inputs.append(f"[ov{i}][oa{i}]")
    chains.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[outv][outa]")

    script = workdir / f"{dest.stem}.filter.txt"
    script.write_text(";\n".join(chains))
    _run_ffmpeg_progress(
        [
            ffmpeg,
            "-y",
            "-progress",
            "pipe:1",
            "-nostats",
            *_seek_inputs(video, windows),
            "-/filter_complex",
            str(script),
            "-map",
            "[outv]",
            "-map",
            "[outa]",
            *VIDEO_CODEC,
            *AUDIO_CODEC,
            str(dest),
        ],
        bar,
        base,
        span,
    )


def concat_clips(ffmpeg: str, clips: list[Path], out: Path) -> None:
    """Concatenate clips (identical encoding) via the concat demuxer."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        list_path = Path(f.name)
        for clip in clips:
            f.write(f"file '{clip.resolve()}'\n")
    try:
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c",
            "copy",
            str(out),
        ]
        run(cmd)
    finally:
        list_path.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "videos",
        type=Path,
        nargs="+",
        help="source video file(s), processed in order",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("supercut.mp4"),
        help="output supercut path (default: supercut.mp4)",
    )
    p.add_argument(
        "--word",
        required=True,
        help="word to match; matches this word + variants",
    )
    p.add_argument(
        "--pad",
        type=float,
        default=0.0,
        help="seconds of padding before/after each word (default: 0.0)",
    )
    p.add_argument(
        "--all-speakers",
        action="store_true",
        help="keep clips from every speaker. By default only the primary speaker's "
        "clips are kept: clips are clustered by voice and the largest cluster (the "
        "person who says the word most) wins, dropping everyone else.",
    )
    p.add_argument(
        "--dedup",
        action="store_true",
        help=f"remove acoustically near-duplicate clips when there are more than "
        f"{DEFAULT_DEDUP_MAX} of them: cluster clips by sound and keep one random clip "
        f"per cluster, auto-scaling to land around {DEFAULT_DEDUP_MAX}. Off by default.",
    )
    p.add_argument(
        "--model",
        required=True,
        help="path to a whisper.cpp ggml model (e.g. ggml-medium.en.bin)",
    )
    p.add_argument(
        "--vad-model",
        required=True,
        help="path to a whisper.cpp Silero VAD ggml model (VAD is always on; "
        "non-speech is skipped, a big speedup)",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=os.cpu_count() or 4,
        help="whisper threads (default: all CPUs; perf-only, doesn't affect cache)",
    )
    return p.parse_args()


def resolve_vad_model(path: str) -> str:
    """Validate the explicitly-passed Silero VAD model path (VAD always runs)."""
    if not Path(path).is_file():
        die(f"VAD model not found: {path}")
    return path


def resolve_audio(videos: list[Path]) -> list[Path]:
    """Map each video to its inferred audio file (``<video>.wav``)."""
    return [v.with_suffix(".wav") for v in videos]


# whisper.cpp DTW alignment-head presets (must match the model architecture).
DTW_PRESETS = {
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "medium",
    "medium.en",
    "large.v1",
    "large.v2",
    "large.v3",
    "large.v3-turbo",
}


def derive_dtw_preset(model: str) -> str | None:
    """Guess the DTW preset from a model filename, e.g. ggml-medium.en.bin -> medium.en."""
    name = Path(model).name
    if name.endswith(".bin"):
        name = name[:-4]
    name = re.sub(r"^ggml-", "", name)
    name = re.sub(r"-q\d.*$", "", name)  # drop quantization suffix (-q5_0, -q8_0, ...)
    return name if name in DTW_PRESETS else None


def build_whisper_args(
    args: argparse.Namespace, vad_model: str
) -> tuple[list[str], str]:
    """Assemble whisper.cpp flags and the cache signature of output-affecting ones.

    Greedy decoding (``-bs 1 -bo 1``), VAD, and DTW token timestamps change the
    transcript, so they go into the cache signature; thread count is perf-only and
    is deliberately left out so changing it doesn't invalidate the cache.
    """
    decode_args = ["-bs", "1", "-bo", "1"]  # greedy: no beam search
    # VAD is always on: non-speech (silence, applause, music) is skipped, which is
    # a large speedup on long recordings. The model is resolved in `resolve_vad_model`.
    decode_args += ["--vad", "--vad-model", vad_model]
    vad_sig = Path(vad_model).name

    # DTW gives far more accurate word timestamps than the default heuristic ones; the
    # preset is always derived from the model name.
    dtw_sig = "off"
    preset = derive_dtw_preset(args.model)
    if preset is None:
        print(
            f"warning: could not derive a DTW preset from {args.model}; word "
            "timestamps will be less accurate.",
            file=sys.stderr,
        )
    else:
        decode_args += ["-dtw", preset]
        dtw_sig = preset

    whisper_args = decode_args + ["-t", str(args.threads)]
    params_sig = f"bs=1,bo=1,vad={vad_sig},dtw={dtw_sig}"
    return whisper_args, params_sig


def main() -> None:
    args = parse_args()

    ffmpeg = resolve_ffmpeg(None)
    ffprobe = resolve_ffprobe(None, ffmpeg)
    if not Path(args.model).is_file():
        die(f"model file not found: {args.model}")

    audios = resolve_audio(args.videos)
    for video, audio in zip(args.videos, audios):
        if not video.is_file():
            die(f"video not found: {video}")
        if not audio.is_file():
            extract_audio(ffmpeg, video, audio)

    server_bin = shutil.which(WHISPER_SERVER) or (
        WHISPER_SERVER if Path(WHISPER_SERVER).is_file() else None
    )
    if not server_bin:
        die(
            f"{WHISPER_SERVER} not found on PATH; build it in whisper.cpp "
            f"(cmake --build build --target whisper-server) and put it on PATH"
        )
    font = resolve_font(None)
    cache_dir = CACHE_DIR
    chunk_seconds = max(1, min(int(DEFAULT_CHUNK_MINUTES * 60), MAX_CHUNK_SECONDS))
    vad_model = resolve_vad_model(args.vad_model)
    whisper_args, params_sig = build_whisper_args(args, vad_model)

    # Start one whisper-server child lazily -- only when a chunk actually needs
    # transcribing -- so a fully-cached run never pays the model-load cost. It is
    # kept warm across every chunk and file of this run and stopped in `finally`.
    server_box: list[WhisperServer] = []

    def make_server() -> WhisperServer:
        if not server_box:
            server = WhisperServer(server_bin, args.model, whisper_args)
            server.start()
            server_box.append(server)
        return server_box[0]

    aligner_box: list[Aligner] = []

    def make_aligner() -> Aligner:
        if not aligner_box:
            aligner_box.append(Aligner(ffmpeg, None, ALIGN_CONTEXT, ALIGN_MARGIN))
        return aligner_box[0]

    speaker_box: list[speaker.SpeakerEmbedder] = []

    def make_speaker() -> speaker.SpeakerEmbedder:
        if not speaker_box:
            speaker_box.append(speaker.SpeakerEmbedder())
        return speaker_box[0]

    workdir = Path(tempfile.mkdtemp(prefix="supercut_"))
    try:
        # Per-video windows, in order. Each window is (start, end, match_count).
        video_windows: list[tuple[Path, list[tuple[float, float, int]]]] = []
        for vi, (video, audio) in enumerate(zip(args.videos, audios)):
            vdir = workdir / f"v{vi:02d}"
            vdir.mkdir()
            words = transcribe_words(
                make_server,
                args.model,
                audio,
                vdir,
                cache_dir,
                ffmpeg,
                ffprobe,
                chunk_seconds,
                params_sig,
            )
            indices = match_indices(words, args.word)
            # Sharpen each matched word's boundaries with forced alignment, keeping
            # whisper's rough timestamps wherever alignment can't be done.
            akey = (
                align_cache_key(
                    audio,
                    args.model,
                    params_sig,
                    args.word,
                    ALIGN_CONTEXT,
                    ALIGN_MARGIN,
                )
                if cache_dir
                else None
            )
            refined = (
                cached_refine(
                    make_aligner,
                    audio,
                    words,
                    indices,
                    vdir,
                    cache_dir,
                    akey,
                    desc=f"aligning {video.name}",
                )
                if indices
                else {}
            )
            matches = [
                (*refined.get(i, (words[i][0], words[i][1])), words[i][2])
                for i in indices
            ]
            windows = build_windows(matches, args.pad)
            note = (
                f" ({len(windows)} clip(s) after merging overlaps)"
                if len(windows) != len(matches)
                else ""
            )
            print(
                f'{video.name}: {len(matches)} occurrence(s) of "{args.word}" '
                f"({len(refined)} alignment-refined){note}",
                file=sys.stderr,
            )
            video_windows.append((video, windows))

        # Primary-speaker filter (on by default; --all-speakers opts out). Embed every
        # matched clip with a speaker model (cached per video, reusing the windowed
        # reader), pool the embeddings globally so one primary speaker is chosen across
        # all inputs, cluster by voice, and keep only the dominant speaker's clips. The
        # model loads lazily -- only on a cache miss -- so an opted-out, fully-cached, or
        # no-match run never pays for it. This only shrinks the window list; the dedup
        # pass and the exporter are unaffected.
        if not args.all_speakers and sum(len(w) for _, w in video_windows) >= 2:
            rows = []
            provenance = []  # (video_idx, window_idx) per row
            for vi, (video, windows) in enumerate(video_windows):
                if not windows:
                    continue
                skey = (
                    speaker_embed_cache_key(
                        audios[vi],
                        args.model,
                        params_sig,
                        args.word,
                        ALIGN_CONTEXT,
                        ALIGN_MARGIN,
                        args.pad,
                    )
                    if cache_dir
                    else None
                )
                embeds = cached_speaker_embed(
                    make_speaker,
                    audios[vi],
                    windows,
                    cache_dir,
                    skey,
                    desc=f"speaker-embedding {video.name}",
                )
                rows.extend(
                    embeds
                    if isinstance(embeds, list)
                    else embeds.detach().cpu().tolist()
                )
                provenance.extend((vi, wi) for wi in range(len(windows)))
            kept = {provenance[i] for i in speaker.select_primary(rows)}
            video_windows = [
                (video, [w for wi, w in enumerate(windows) if (vi, wi) in kept])
                for vi, (video, windows) in enumerate(video_windows)
            ]
            print(
                f"primary speaker: kept {len(kept)} of {len(rows)} clip(s)",
                file=sys.stderr,
            )

        # Optional acoustic dedup: only when there are more clips than DEFAULT_DEDUP_MAX
        # do we embed every clip (cached per video, reusing the alignment model),
        # cluster them globally, and keep one random clip per cluster -- auto-scaling
        # toward the target so the supercut isn't padded out with clips that sound
        # alike. At or below the cap we keep everything and skip embedding entirely (no
        # cost). This only shrinks the window list -- the exporter is unaffected.
        if args.dedup and sum(len(w) for _, w in video_windows) > DEFAULT_DEDUP_MAX:
            import dedup

            rows: list = []
            provenance: list[tuple[int, int]] = []  # (video_idx, window_idx) per row
            for vi, (video, windows) in enumerate(video_windows):
                if not windows:
                    continue
                ekey = embed_cache_key(
                    audios[vi],
                    args.model,
                    params_sig,
                    args.word,
                    ALIGN_CONTEXT,
                    ALIGN_MARGIN,
                    args.pad,
                )
                embeds = cached_embed(
                    make_aligner,
                    audios[vi],
                    windows,
                    cache_dir,
                    ekey,
                    desc=f"embedding {video.name}",
                )
                rows.extend(
                    embeds
                    if isinstance(embeds, list)
                    else embeds.detach().cpu().tolist()
                )
                provenance.extend((vi, wi) for wi in range(len(windows)))
            kept = {
                provenance[i] for i in dedup.select_survivors(rows, DEFAULT_DEDUP_MAX)
            }
            video_windows = [
                (video, [w for wi, w in enumerate(windows) if (vi, wi) in kept])
                for vi, (video, windows) in enumerate(video_windows)
            ]
            print(
                f"dedup: {len(rows)} clip(s) -> {len(kept)} kept "
                f"(max {DEFAULT_DEDUP_MAX})",
                file=sys.stderr,
            )

        total_clips = sum(len(w) for _, w in video_windows)
        if total_clips == 0:
            die(f'no occurrences of "{args.word}" found in any input')
        total_matches = sum(c for _, w in video_windows for _, _, c in w)
        out_seconds = sum(e - s for _, w in video_windows for s, e, _ in w)

        # Per-clip counter numbers. With dedup on, the overlay counts surviving clips
        # (1..N) so the final number is how many clips the viewer actually sees;
        # otherwise it's the cumulative occurrence count (a merged clip advances it by
        # >1), so the last clip shows the true total occurrences.
        if args.dedup:
            labels = list(range(1, total_clips + 1))
        else:
            labels = []
            running = 0
            for _, windows in video_windows:
                for _s, _e, count in windows:
                    running += count
                    labels.append(running)

        print(
            f"total: {total_clips} clip(s), {total_matches} occurrence(s), "
            f"{out_seconds:.1f}s of output",
            file=sys.stderr,
        )

        # Render the clips in passes of at most RENDER_BATCH (so ffmpeg never opens
        # more than that many seeked inputs at once -- bounding peak memory), then
        # join the parts losslessly. One progress bar spans the whole supercut,
        # advanced by ffmpeg's reported output time per part. A batch never crosses
        # a video boundary, so each pass's seeked inputs target a single source.
        parts: list[Path] = []
        idx = 0  # index into the global cumulative `labels`
        base = 0.0
        with tqdm(
            total=math.ceil(out_seconds), desc="rendering", unit="s", leave=True
        ) as bar:
            for video, windows in video_windows:
                for start in range(0, len(windows), RENDER_BATCH):
                    batch = windows[start : start + RENDER_BATCH]
                    span = sum(e - s for s, e, _ in batch)
                    part = workdir / f"part_{len(parts):03d}.mp4"
                    cut_video_part(
                        ffmpeg,
                        video,
                        batch,
                        labels[idx : idx + len(batch)],
                        args.word,
                        font,
                        part,
                        workdir,
                        bar,
                        base,
                        span,
                    )
                    parts.append(part)
                    idx += len(batch)
                    base += span

        if len(parts) == 1:
            shutil.move(str(parts[0]), str(args.output))
        else:
            print("concatenating ...", file=sys.stderr)
            concat_clips(ffmpeg, parts, args.output)
        print(f"\nwrote supercut: {args.output} ({total_clips} clips)", file=sys.stderr)
    finally:
        if server_box:
            server_box[0].stop()  # tear down the warm whisper-server child
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
