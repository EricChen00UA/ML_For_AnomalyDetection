"""k-means normal model: anomaly score = distance to the nearest cluster center.
k-means 正常模型：把大量正常 patch 分成 K 群，每群用一個中心 (centroid) 代表，
等於把「正常長什麼樣子」濃縮成 K 個典型樣本。新 patch 離最近的中心越遠，就越不像任何一種正常樣子。

    k-means (Lloyd's algorithm), repeated until the centers stop moving:
        1. assign every patch to its nearest center
        2. move every center to the mean of the patches assigned to it
    score(x) = min_j || x - c_j ||
Fitting uses sklearn.cluster.KMeans (k-means++ initialisation); the scoring is our own code.
"""
from __future__ import annotations

import numpy as np

from ..distances import knn_distance
from ..memory import kmeans_centers
from .base import PatchModel


class KMeansModel(PatchModel):
    name = "kmeans"

    def __init__(self, n_clusters=50, seed=0, max_iter=100):
        self.n_clusters = int(n_clusters)
        self.seed = seed
        self.max_iter = int(max_iter)

    def params(self) -> dict:
        return {"n_clusters": self.n_clusters}

    def fit(self, patches: np.ndarray) -> "KMeansModel":
        self.centers_ = kmeans_centers(patches, self.n_clusters, self.seed, max_fit=len(patches),
                                       max_iter=self.max_iter)
        return self

    def score_patches(self, patches: np.ndarray) -> np.ndarray:
        return knn_distance(patches, self.centers_, k=1)   # distance to the closest center

    def memory_floats(self) -> int:
        return int(self.centers_.size)
