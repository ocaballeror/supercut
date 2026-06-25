"""Primary-speaker filtering for supercut clips.

The target word is often spoken by several people, but we only want the clips of
the one person who dominates the recording. This module embeds each matched-word
clip with a dedicated *speaker* model (SpeechBrain ECAPA-TDNN -- it encodes *who*
is talking, independent of *what* they say, unlike the wav2vec2 content embeddings
used for similarity-dedup), clusters the clips by voice, and keeps the largest
cluster as the primary speaker.

`SpeakerEmbedder` mirrors `Aligner`: it loads its model once, reads each clip's
audio windowed (reusing `forced_align._WavReader`, never the whole file), and
batches inference. `select_primary` does the clustering/selection with memory
bounded *independently of the clip count* -- it clusters at most a random
subsample, derives one centroid per speaker, then assigns every clip to its
nearest centroid in batches. So nothing here assumes a bounded number of clips,
which would grow with input length.
"""

from __future__ import annotations

import sys

import torch
from tqdm import tqdm

from forced_align import _WavReader, pick_device

# A single matched word is only ~1 s -- thin for speaker ID -- so for *embedding*
# (not the cut) we read a wider voice window: this much extra audio on each side,
# capped at the ceiling. Wider gives the model more voice but risks catching a
# neighbouring turn; ~1 s is a good compromise. These are part of the cache key.
SPEAKER_WINDOW_PAD = 1.0  # seconds added each side of the clip, embed-only
SPEAKER_MAX_SECONDS = 8.0  # hard ceiling on the audio span read per clip

# Average-linkage agglomerative clustering threshold, in *cosine distance*
# (1 - cosine similarity) on L2-normalized ECAPA embeddings. Clips closer than this
# are treated as the same voice. A tuned constant, not a CLI knob: lower splits
# speakers more aggressively, higher merges them. ECAPA same-speaker pairs sit well
# below this and different speakers well above it.
SPEAKER_DISTANCE_THRESHOLD = 0.7

# Cluster at most this many clips to decide who the speakers are; every clip is then
# assigned to the nearest resulting centroid. Bounds the O(N^2) clustering memory
# regardless of how many matched clips a multi-hour input yields.
SPEAKER_CLUSTER_SAMPLE_CAP = 2000

# Clips per model forward pass / per nearest-centroid assignment batch.
_EMBED_BATCH = 16
_ASSIGN_BATCH = 4096

# ECAPA-TDNN voxceleb checkpoint -- a standard speaker-verification embedding model.
_ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
_ECAPA_SR = 16000  # the model expects 16 kHz mono

# ECAPA's Fbank + dilated-conv stack needs several frames of input; a clip of only a
# few hundred samples (a near-empty/EOF window) collapses the conv to ~1 frame and
# crashes its padding. Pad every batch's width up to this floor (~1 s -> ~100 frames),
# comfortably above the stack's needs. Real frames are still masked via `wav_lens`, so
# a genuinely tiny clip just contributes its few frames (or, if empty, a near-zero
# vector that clusters out on its own).
_MIN_SPEAKER_SAMPLES = _ECAPA_SR


class SpeakerEmbedder:
    """Loads the ECAPA-TDNN speaker model once and embeds clip windows on demand."""

    def __init__(self, device: str | None = None):
        from speechbrain.inference.speaker import EncoderClassifier

        self.device = pick_device(device)  # CUDA if available, else CPU (skip MPS)
        self.sample_rate = _ECAPA_SR
        # speechbrain wants an indexed CUDA string ("cuda:0"); bare "cuda" makes it warn
        # and fall back. Tensor .to("cuda") is unaffected, so self.device stays as-is.
        run_device = "cuda:0" if self.device == "cuda" else self.device
        self.model = EncoderClassifier.from_hparams(
            source=_ECAPA_SOURCE,
            run_opts={"device": run_device},
        )
        print(f"speaker model loaded on {self.device}", file=sys.stderr)

    def _embed_batch(self, wavs: list["torch.Tensor"]) -> "torch.Tensor":
        """L2-normalized speaker embedding for each ``[1, T]`` waveform in a batch.

        Waveforms are zero-padded to the batch's longest and ``wav_lens`` (the
        relative real length of each row) lets ECAPA mask the padding, so a batch
        of mixed-length clips embeds correctly in one pass.
        """
        lengths = torch.tensor([float(w.size(1)) for w in wavs])
        maxlen = max(int(lengths.max()), _MIN_SPEAKER_SAMPLES)
        padded = torch.zeros(len(wavs), maxlen)
        for bi, w in enumerate(wavs):
            if w.size(1):
                padded[bi, : w.size(1)] = w[0]
        wav_lens = (lengths / maxlen).clamp(min=1e-6)
        with torch.inference_mode():
            emb = self.model.encode_batch(
                padded.to(self.device), wav_lens.to(self.device)
            )
        emb = emb.squeeze(1)  # [B, 1, D] -> [B, D]
        return torch.nn.functional.normalize(emb.float().cpu(), dim=-1)

    def embed_windows(
        self,
        audio,
        windows: list[tuple[float, float, int]],
        desc: str = "speaker-embedding",
    ) -> "torch.Tensor":
        """Return an ``[N, D]`` tensor of L2-normalized speaker embeddings, one row
        per window (row ``i`` <-> ``windows[i]``).

        Each window's audio is read with `_WavReader` (windowed, O(window) memory --
        never the whole file), widened by `SPEAKER_WINDOW_PAD` on each side and capped
        at `SPEAKER_MAX_SECONDS`, then embedded by ECAPA. Windows are batched by
        similar length to limit padding waste, then scattered back into input order.
        """
        reader = _WavReader(audio, self.sample_rate)
        try:
            wavs = []
            for start, end, *_ in windows:
                rs = max(0.0, start - SPEAKER_WINDOW_PAD)
                re_ = min(rs + SPEAKER_MAX_SECONDS, end + SPEAKER_WINDOW_PAD)
                wavs.append(reader.read(rs, re_))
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


def _agglomerative(sample: "torch.Tensor") -> "list[int]":
    """Average-linkage agglomerative cluster ids for `sample` by cosine distance.

    Done on at most `SPEAKER_CLUSTER_SAMPLE_CAP` rows, so the O(M^2) distance matrix
    scipy builds internally stays bounded. Returns one integer label per row.
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    x = sample.detach().cpu().numpy()
    z = linkage(x, method="average", metric="cosine")
    labels = fcluster(z, t=SPEAKER_DISTANCE_THRESHOLD, criterion="distance")
    return [int(v) for v in labels]


def select_primary(embeddings) -> list[int]:
    """Return the sorted indices of clips spoken by the primary (dominant) speaker.

    `embeddings` is an ``[N, D]`` tensor (or nested list) of L2-normalized per-clip
    speaker embeddings. We cluster at most a random subsample of `SPEAKER_CLUSTER_
    SAMPLE_CAP` clips into voices, build one centroid per voice, pick the voice with
    the most members as primary, then assign *every* clip to its nearest centroid in
    batches and keep those nearest the primary one. Memory is bounded regardless of
    `N`. Fewer than two clips keeps everything.
    """
    x = torch.as_tensor(embeddings, dtype=torch.float32)
    n = x.size(0)
    if n < 2:
        return list(range(n))

    if n > SPEAKER_CLUSTER_SAMPLE_CAP:
        sample_idx = torch.randperm(n)[:SPEAKER_CLUSTER_SAMPLE_CAP]
    else:
        sample_idx = torch.arange(n)
    sample = x[sample_idx]
    labels = _agglomerative(sample)

    # One re-normalized centroid per cluster; the primary cluster is the largest.
    by_label: dict[int, list[int]] = {}
    for row, lab in enumerate(labels):
        by_label.setdefault(lab, []).append(row)
    ordered = sorted(by_label.items(), key=lambda kv: kv[0])
    centroids = torch.stack(
        [torch.nn.functional.normalize(sample[rows].mean(dim=0), dim=0)
         for _, rows in ordered]
    )
    primary = max(range(len(ordered)), key=lambda c: len(ordered[c][1]))

    # Assign all N clips to their nearest centroid (largest cosine similarity, i.e.
    # largest dot product since everything is L2-normalized), in bounded batches.
    kept: list[int] = []
    for k in range(0, n, _ASSIGN_BATCH):
        block = x[k : k + _ASSIGN_BATCH]
        nearest = (block @ centroids.t()).argmax(dim=1)
        for j in range(block.size(0)):
            if int(nearest[j]) == primary:
                kept.append(k + j)
    return kept
