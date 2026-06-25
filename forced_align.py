"""Forced alignment of matched word timestamps using a torchaudio wav2vec2 model.

whisper.cpp's word timestamps (even with DTW) are only approximate, which makes
clips clip the target word or trail into silence. We refine only the words we
actually cut: for each match we align a small window of surrounding words to its
audio span with a CTC phoneme aligner (the same approach WhisperX uses), then read
off the target word's precise boundaries.

Transcription stays on whisper.cpp; this just sharpens the timestamps we cut on.
"""

from __future__ import annotations

import re
import sys
import wave
from collections import namedtuple
from pathlib import Path

import torch
import torchaudio
from tqdm import tqdm

# MMS_FA's dictionary is lowercase a-z plus apostrophe; strip everything else.
_NORM_RE = re.compile(r"[^a-z']")

# If a multi-word context window would span more audio than this, fall back to
# aligning the target word alone in a tight window (handles words isolated by long
# silences, where a neighbor sits seconds away).
_MAX_WINDOW_SECONDS = 15.0

# How many windows to pad together into a single model forward pass. Windows are
# sorted by length first so each batch pads to a similar size (little waste).
_ALIGN_BATCH = 16

# Same idea for the similarity-dedup embeddings: how many clips to embed per forward
# pass, and a safety ceiling on the audio span read per clip. Clips are a single word
# (~1s, rarely past a few seconds even when merged), so the cap essentially never
# bites -- it just guards against a pathological merged window.
_EMBED_BATCH = 16
_EMBED_MAX_SECONDS = 10.0

# wav2vec2's conv feature extractor needs ~400 input samples (~25 ms) to yield even
# one output frame. Forced alignment skips windows shorter than that, but the
# embedding pass must still emit one row per window, so we pad every batch's width up
# to this floor -- otherwise a batch of very short or empty clips would collapse the
# conv input to zero width and crash. Clips with real samples still contribute only
# those frames to the masked mean; a genuinely empty window yields a zero vector.
_MIN_EMBED_SAMPLES = 400

# A planned alignment: which matched word, where its window starts (absolute secs),
# the sliced waveform, the window's word transcript, and the target word's position
# within that transcript.
_Plan = namedtuple("_Plan", "index win_start wav transcript target_pos")


class _WavReader:
    """Random-access reader for a PCM WAV that reads only the requested span.

    We deliberately avoid ``torchaudio.load``: its torchcodec backend decodes the
    *entire* file even for a windowed request (a single 3 s read of a 15-hour file
    spikes RAM into the multi-GB range and gets the process OOM-killed). ``extract_
    audio`` writes 16-bit mono 16 kHz PCM, so we seek in the PCM stream and read
    just each window's frames -- O(window) memory. Channels are averaged and the
    slice is resampled if the file isn't already at the target rate (usually a
    no-op), so other PCM inputs still work.
    """

    def __init__(self, path: Path, target_sr: int):
        self._wav = wave.open(str(path), "rb")
        self.sr = self._wav.getframerate()
        self.channels = self._wav.getnchannels()
        self.width = self._wav.getsampwidth()
        self.n_frames = self._wav.getnframes()
        self.target_sr = target_sr
        if self.width != 2:
            raise ValueError(
                f"unsupported WAV sample width {self.width * 8}-bit; expected 16-bit PCM"
            )

    def read(self, start: float, end: float):
        """Return a ``[1, T]`` waveform for ``[start, end]`` seconds at the target rate."""
        s = max(0, int(start * self.sr))
        e = min(self.n_frames, int(round(end * self.sr)))
        if e <= s:
            return torch.zeros(1, 0)
        self._wav.setpos(s)
        raw = self._wav.readframes(e - s)
        data = torch.frombuffer(bytearray(raw), dtype=torch.int16).float() / 32768.0
        if self.channels > 1:
            data = data.view(-1, self.channels).mean(dim=1)
        wav = data.unsqueeze(0)
        if self.sr != self.target_sr:
            wav = torchaudio.functional.resample(wav, self.sr, self.target_sr)
        return wav

    def close(self) -> None:
        self._wav.close()


def _norm(text: str) -> str:
    return _NORM_RE.sub("", text.lower())


def pick_device(explicit: str | None) -> str:
    """Choose a torch device. CPU by default: the CTC forced-align op has no MPS
    kernel, and the windows are tiny so CPU is plenty fast."""
    if explicit:
        return explicit
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Aligner:
    """Loads the alignment model once and refines word timestamps on demand."""

    def __init__(self, ffmpeg: str, device: str | None = None,
                 context: int = 4, margin: float = 0.25):
        self.ffmpeg = ffmpeg
        self.device = pick_device(device)
        self.context = context
        self.margin = margin
        self.bundle = torchaudio.pipelines.MMS_FA
        self.model = self.bundle.get_model().to(self.device)
        self.model.eval()
        # The MMS_FA wrapper's forward isn't batch-safe (it normalizes across the
        # whole tensor and hard-codes batch=1 for the <star> token), so we drive the
        # inner model directly and replicate its three post-steps per row instead.
        self._inner = self.model.model
        self._normalize = self.model.normalize_waveform
        self._log_softmax = self.model.apply_log_softmax
        self._append_star = self.model.append_star
        self.tokenizer = self.bundle.get_tokenizer()
        self.aligner = self.bundle.get_aligner()
        self.sample_rate = self.bundle.sample_rate
        print(f"alignment model loaded on {self.device}", file=sys.stderr)

    def _plan_one(
        self, words: list[tuple[float, float, str]], i: int, reader: _WavReader
    ) -> "_Plan | None":
        """Work out word `i`'s alignment window and read its waveform (no inference)."""
        lo = max(0, i - self.context)
        hi = min(len(words) - 1, i + self.context)
        win = words[lo:hi + 1]
        win_start = max(0.0, win[0][0] - self.margin)
        win_end = win[-1][1] + self.margin

        # If neighbors are far away (long silences), align the target alone.
        if win_end - win_start > _MAX_WINDOW_SECONDS:
            lo = hi = i
            win = [words[i]]
            win_start = max(0.0, words[i][0] - self.margin)
            win_end = words[i][1] + self.margin

        transcript: list[str] = []
        target_pos: int | None = None
        for j, (_s, _e, text) in enumerate(win):
            norm = _norm(text)
            if not norm:
                continue
            if lo + j == i:
                target_pos = len(transcript)
            transcript.append(norm)
        if target_pos is None or not transcript:
            return None

        wav = reader.read(win_start, win_end)
        if wav.size(1) < int(0.05 * self.sample_rate):  # too short to align
            return None
        return _Plan(i, win_start, wav, transcript, target_pos)

    def _emit(self, batch: list["_Plan"]):
        """Padded forward pass over `batch`; return (emission, per-row frame lengths).

        Each window is layer-normalized over its own (pre-padding) length to match
        the wrapper, then zero-padded to the batch's longest. `lengths` lets the
        encoder mask the padding, so each row's first ``out_lengths[i]`` frames are
        that window's real emission. Log-softmax and the <star> token are applied
        across the whole batch (the steps the wrapper does, but batch-correctly).
        """
        lengths = torch.tensor([p.wav.size(1) for p in batch])
        maxlen = int(lengths.max())
        padded = torch.zeros(len(batch), maxlen)
        for bi, p in enumerate(batch):
            w = torch.nn.functional.layer_norm(p.wav, p.wav.shape) if self._normalize else p.wav
            padded[bi, : w.size(1)] = w[0]
        with torch.inference_mode():
            emission, out_lengths = self._inner(padded.to(self.device), lengths.to(self.device))
        if self._log_softmax:
            emission = torch.log_softmax(emission, dim=-1)
        if self._append_star:
            star = torch.zeros(
                (emission.size(0), emission.size(1), 1),
                dtype=emission.dtype, device=emission.device,
            )
            emission = torch.cat((emission, star), dim=-1)
        return emission, out_lengths

    def _align_batch(self, batch: list["_Plan"]) -> list["tuple[float, float] | None"]:
        """Align a batch of windows in one forward pass; return (start, end) secs each."""
        emission, out_lengths = self._emit(batch)
        results: list[tuple[float, float] | None] = []
        for bi, p in enumerate(batch):
            frames = int(out_lengths[bi])
            try:
                token_spans = self.aligner(emission[bi, :frames], self.tokenizer(p.transcript))
                spans = token_spans[p.target_pos]
                ratio = p.wav.size(1) / frames  # this window's samples per emission frame
                start = ratio * spans[0].start / self.sample_rate
                end = ratio * spans[-1].end / self.sample_rate
                results.append((p.win_start + start, p.win_start + end))
            except Exception as exc:  # alignment can fail on odd tokens/audio
                print(f"  alignment failed near {p.win_start:.1f}s: {exc}", file=sys.stderr)
                results.append(None)
        return results

    def refine(
        self, audio: Path, words: list[tuple[float, float, str]],
        indices: list[int], scratch_dir: Path, desc: str = "aligning",
    ) -> dict[int, tuple[float, float]]:
        """Return refined absolute (start, end) for each alignable matched index."""
        reader = _WavReader(audio, self.sample_rate)
        try:
            plans = [p for p in (self._plan_one(words, i, reader) for i in indices)
                     if p is not None]
        finally:
            reader.close()
        # Sort by length so each padded batch holds similarly-sized windows.
        plans.sort(key=lambda p: p.wav.size(1))

        print(
            f"forced-aligning {len(indices)} matched word(s) on {self.device} ...",
            file=sys.stderr,
        )
        refined: dict[int, tuple[float, float]] = {}
        with tqdm(total=len(plans), desc=desc, unit="word", leave=True) as bar:
            for k in range(0, len(plans), _ALIGN_BATCH):
                batch = plans[k:k + _ALIGN_BATCH]
                for p, result in zip(batch, self._align_batch(batch)):
                    if result is not None:
                        refined[p.index] = result
                bar.update(len(batch))
        return refined

    def _embed_batch(self, wavs: list["torch.Tensor"]) -> "torch.Tensor":
        """Mean-pooled, L2-normalized wav2vec2 embedding for each waveform in a batch.

        Mirrors `_emit`'s padding: each window is layer-normed over its own length,
        zero-padded to the batch max, and the encoder masks the padding via `lengths`.
        We pull the last transformer layer's features (richer than the char logits)
        and mean-pool only each row's real frames, then L2-normalize so two clips that
        sound alike sit close on the unit sphere (cosine similarity).
        """
        lengths = torch.tensor([w.size(1) for w in wavs])
        maxlen = max(int(lengths.max()), _MIN_EMBED_SAMPLES)
        padded = torch.zeros(len(wavs), maxlen)
        for bi, w in enumerate(wavs):
            if w.size(1) == 0:
                continue  # empty window -> leave the row silent (a zero embedding)
            x = torch.nn.functional.layer_norm(w, w.shape) if self._normalize else w
            padded[bi, : w.size(1)] = x[0]
        with torch.inference_mode():
            feats_list, out_lengths = self._inner.extract_features(
                padded.to(self.device), lengths.to(self.device)
            )
        feats = feats_list[-1]  # [B, T, D] last layer
        out_lengths = out_lengths.to(feats.device)
        frame_idx = torch.arange(feats.size(1), device=feats.device)[None, :]
        mask = (frame_idx < out_lengths[:, None]).unsqueeze(-1).to(feats.dtype)
        pooled = (feats * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return torch.nn.functional.normalize(pooled, dim=-1)

    def embed_windows(
        self,
        audio: Path,
        windows: list[tuple[float, float, int]],
        desc: str = "embedding",
    ) -> "torch.Tensor":
        """Return an ``[N, D]`` tensor of L2-normalized acoustic embeddings, one row
        per window (row ``i`` ↔ ``windows[i]``), for the similarity-dedup pass.

        Each window's audio span is read with `_WavReader` (windowed, O(window)
        memory -- never the whole file), capped at `_EMBED_MAX_SECONDS`, then embedded
        via the same wav2vec2 model used for alignment. Windows are batched by similar
        length to limit padding waste, then scattered back into input order.
        """
        reader = _WavReader(audio, self.sample_rate)
        try:
            wavs = [
                reader.read(start, min(end, start + _EMBED_MAX_SECONDS))
                for start, end, *_ in windows
            ]
        finally:
            reader.close()
        order = sorted(range(len(wavs)), key=lambda i: wavs[i].size(1))
        embeds: list["torch.Tensor | None"] = [None] * len(wavs)
        with tqdm(total=len(wavs), desc=desc, unit="clip", leave=True) as bar:
            for k in range(0, len(order), _EMBED_BATCH):
                idx = order[k : k + _EMBED_BATCH]
                for i, vec in zip(idx, self._embed_batch([wavs[i] for i in idx])):
                    embeds[i] = vec
                bar.update(len(idx))
        return torch.stack([e for e in embeds])
