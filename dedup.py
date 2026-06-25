"""Acoustic near-duplicate removal for supercut clips.

Given one L2-normalized embedding per clip (from the forced-alignment wav2vec2
encoder, see `Aligner.embed_windows`), cluster the clips and keep a single random
representative from each cluster, so a long supercut isn't padded out with clips
that all sound alike.

The output size auto-scales toward a soft target (the caller's `--dedup-max`,
default ~120): fewer clips than that keep everything, while more collapse into about
that many survivors -- the more clips there are, the bigger each cluster, with no
knob to tune. Selection is intentionally random and uncached -- re-running reshuffles
which clip represents each cluster.
"""

from __future__ import annotations

import random

import torch

# Cap on k-means refinement passes; the embeddings are tiny so it converges fast.
_KMEANS_ITERS = 20


def _kmeans(x: torch.Tensor, k: int) -> torch.Tensor:
    """Assign each row of `x` to one of `k` clusters; return an ``[N]`` id tensor.

    `x` is expected L2-normalized, so squared-Euclidean distance ranks the same as
    cosine distance. Centroids start at `k` random distinct points and are refined
    by the usual assign/recompute loop (re-normalized each step so they stay on the
    unit sphere). Empty clusters are simply left empty -- they just yield one fewer
    survivor, which is harmless.
    """
    n = x.size(0)
    centroids = x[torch.randperm(n)[:k]].clone()
    assign = torch.full((n,), -1, dtype=torch.long)
    for _ in range(_KMEANS_ITERS):
        new_assign = torch.cdist(x, centroids).argmin(dim=1)
        if torch.equal(new_assign, assign):
            break
        assign = new_assign
        for c in range(k):
            members = x[assign == c]
            if members.numel():
                centroids[c] = torch.nn.functional.normalize(members.mean(dim=0), dim=0)
    return assign


def select_survivors(embeddings, target: int) -> list[int]:
    """Return the sorted indices of clips to keep, keeping about `target` of them.

    `embeddings` is an ``[N, D]`` tensor (or nested list) of L2-normalized per-clip
    embeddings. Clusters them into ``min(N, target)`` groups and picks one random
    member of each, so near-duplicates collapse to a single clip. If `N <= target`
    every clip survives; k-means may leave some clusters empty, so the result is *at
    most* `target` -- a soft cap, not an exact count.
    """
    x = torch.as_tensor(embeddings, dtype=torch.float32)
    n = x.size(0)
    k = min(n, target)
    if k >= n or k <= 0:
        return list(range(n))
    assign = _kmeans(x, k)
    kept = [
        random.choice(members)
        for c in range(k)
        if (members := [i for i in range(n) if assign[i] == c])
    ]
    return sorted(kept)
