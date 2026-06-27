"""Standalone body ReID: identity database and conflict resolution."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from sklearn.neighbors import NearestNeighbors


@dataclass
class IdentityRecord:
  """Single appearance observation linked to an identity cluster."""
  identity_id: int
  descriptor: np.ndarray
  frame_idx: int
  track_id: int


@dataclass
class IdentityCluster:
  """Cluster representing a known person identity."""
  identity_id: int
  descriptors: List[np.ndarray] = field(default_factory=list)
  centroid: Optional[np.ndarray] = None

  def add(self, descriptor: np.ndarray, max_size: int = 50):
    self.descriptors.append(descriptor.copy())
    if len(self.descriptors) > max_size:
      self.descriptors = self.descriptors[-max_size:]
    self._update_centroid()

  def _update_centroid(self):
    if not self.descriptors:
      self.centroid = None
      return
    c = np.mean(np.stack(self.descriptors, axis=0), axis=0)
    norm = np.linalg.norm(c) + 1e-12
    self.centroid = (c / norm).astype(np.float32)


class IdentityDatabase:
  """kNN-based identity database with centroid fallback."""

  def __init__(self, k: int = 5, radius: float = 0.35,
               use_centroid: bool = True, max_cluster_size: int = 50):
    self.k = k
    self.radius = radius
    self.use_centroid = use_centroid
    self.max_cluster_size = max_cluster_size
    self.clusters: Dict[int, IdentityCluster] = {}
    self._next_id = 1
    self._nn: Optional[NearestNeighbors] = None
    self._index_map: List[Tuple[int, int]] = []

  def _rebuild_index(self):
    vectors, index_map = [], []
    for cid, cluster in self.clusters.items():
      if self.use_centroid and cluster.centroid is not None:
        vectors.append(cluster.centroid)
        index_map.append((cid, -1))
      else:
        for i, d in enumerate(cluster.descriptors):
          vectors.append(d)
          index_map.append((cid, i))
    if not vectors:
      self._nn = None
      self._index_map = []
      return
    X = np.stack(vectors, axis=0)
    self._nn = NearestNeighbors(
        n_neighbors=min(self.k, len(X)), metric="cosine", algorithm="brute")
    self._nn.fit(X)
    self._index_map = index_map

  def query(self, descriptor: np.ndarray) -> Optional[int]:
    """Return best matching identity or None for new identity."""
    if self._nn is None:
      return None
    dists, indices = self._nn.kneighbors(
        descriptor.reshape(1, -1), return_distance=True)
    dists, indices = dists[0], indices[0]
    votes: Dict[int, List[float]] = defaultdict(list)
    for dist, idx in zip(dists, indices):
      cid, _ = self._index_map[idx]
      votes[cid].append(dist)
    best_id, best_dist = None, float("inf")
    for cid, ds in votes.items():
      avg = float(np.mean(ds))
      if avg < best_dist:
        best_dist, best_id = avg, cid
    if best_dist <= self.radius:
      return best_id
    return None

  def register(self, descriptor: np.ndarray) -> int:
    cid = self._next_id
    self._next_id += 1
    cluster = IdentityCluster(identity_id=cid)
    cluster.add(descriptor, self.max_cluster_size)
    self.clusters[cid] = cluster
    self._rebuild_index()
    return cid

  def update(self, identity_id: int, descriptor: np.ndarray):
    if identity_id not in self.clusters:
      return
    self.clusters[identity_id].add(descriptor, self.max_cluster_size)
    self._rebuild_index()


@dataclass
class TrackIdentityHistory:
  """Per-track identity observations within a sliding time window."""
  track_id: int
  records: Deque[IdentityRecord] = field(default_factory=deque)
  resolved_identity: Optional[int] = None

  def add(self, record: IdentityRecord, window: int, current_frame: int):
    self.records.append(record)
    while self.records and current_frame - self.records[0].frame_idx > window:
      self.records.popleft()

  def resolve_majority(self) -> Optional[int]:
    if not self.records:
      self.resolved_identity = None
      return None
    counts: Dict[int, int] = defaultdict(int)
    for r in self.records:
      counts[r.identity_id] += 1
    best = max(counts.items(), key=lambda x: x[1])
    self.resolved_identity = best[0]
    return self.resolved_identity


class StandaloneReIDManager:
  """Standalone ReID pipeline: kNN lookup, majority vote, conflict resolution."""

  def __init__(self, time_window: int = 30, conflict_policy: str = "reset",
               **db_kwargs):
    self.db = IdentityDatabase(**db_kwargs)
    self.time_window = time_window
    self.conflict_policy = conflict_policy
    self.histories: Dict[int, TrackIdentityHistory] = {}

  def process_frame(self, frame_idx: int, assignments: List[Tuple[int, int, np.ndarray]]):
    """Assign identities for (track_id, detection_idx, descriptor) tuples.

    Returns dict track_id -> resolved identity_id.
    """
    active_tracks = set()
    for track_id, _, descriptor in assignments:
      active_tracks.add(track_id)
      identity_id = self.db.query(descriptor)
      if identity_id is None:
        identity_id = self.db.register(descriptor)
      else:
        self.db.update(identity_id, descriptor)
      if track_id not in self.histories:
        self.histories[track_id] = TrackIdentityHistory(track_id=track_id)
      record = IdentityRecord(
          identity_id=identity_id, descriptor=descriptor,
          frame_idx=frame_idx, track_id=track_id)
      self.histories[track_id].add(record, self.time_window, frame_idx)

    stale = [tid for tid in self.histories if tid not in active_tracks]
    for tid in stale:
      del self.histories[tid]

    resolved: Dict[int, Optional[int]] = {}
    for tid in active_tracks:
      resolved[tid] = self.histories[tid].resolve_majority()

    conflicts = self._find_conflicts(resolved)
    if conflicts:
      self._resolve_conflicts(conflicts, resolved)
    return resolved

  def _find_conflicts(self, resolved: Dict[int, Optional[int]]) -> Dict[int, List[int]]:
    inv: Dict[int, List[int]] = defaultdict(list)
    for tid, iid in resolved.items():
      if iid is not None:
        inv[iid].append(tid)
    return {iid: tids for iid, tids in inv.items() if len(tids) > 1}

  def _resolve_conflicts(self, conflicts: Dict[int, List[int]],
                         resolved: Dict[int, Optional[int]]):
    if self.conflict_policy == "reset":
      for tids in conflicts.values():
        for tid in tids:
          resolved[tid] = None
          if tid in self.histories:
            self.histories[tid].resolved_identity = None
    elif self.conflict_policy == "longest_track":
      for tids in conflicts.values():
        winner = min(tids)
        for tid in tids:
          if tid != winner:
            resolved[tid] = None
