"""Constrained average-linkage clustering of window-local speaker embeddings."""

import numpy as np
from numpy.typing import NDArray

SpeakerKey = tuple[int, int]


def link_speakers(
    labels: list[SpeakerKey],
    embeddings: NDArray[np.float32],
    threshold: float,
) -> dict[SpeakerKey, str]:
    """Merge similar voiceprints, keeping speakers in the same window distinct."""
    if not labels:
        return {}
    if len(embeddings) != len(labels) or embeddings.ndim != 2:
        raise ValueError("One speaker embedding is required for every local speaker")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if not np.isfinite(embeddings).all() or np.any(norms <= 1e-8):
        raise ValueError("Invalid speaker embeddings")
    normalized = embeddings / norms
    similarity = normalized @ normalized.T
    windows = np.asarray([window for window, _ in labels])
    blocked = windows[:, None] == windows[None, :]
    active = np.ones(len(labels), dtype=bool)
    sizes = np.ones(len(labels), dtype=int)
    members = {index: [index] for index in range(len(labels))}

    # Lance–Williams average linkage, preserving the original cannot-link constraint.
    while len(members) > 1:
        candidates = np.where(~blocked & active[:, None] & active[None, :], similarity, -np.inf)
        row, column = np.unravel_index(int(np.argmax(candidates)), candidates.shape)
        left, right = int(row), int(column)
        if not np.isfinite(candidates[left, right]) or candidates[left, right] < threshold:
            break
        total = sizes[left] + sizes[right]
        average = (sizes[left] * similarity[left] + sizes[right] * similarity[right]) / total
        similarity[left] = average
        similarity[:, left] = average
        blocked[left] |= blocked[right]
        blocked[:, left] = blocked[left]
        blocked[left, left] = True
        active[right] = False
        sizes[left] = total
        members[left].extend(members.pop(right))

    clusters = sorted(members.values(), key=min)
    return {
        labels[index]: f"SPEAKER_{speaker:02d}"
        for speaker, cluster in enumerate(clusters)
        for index in cluster
    }
