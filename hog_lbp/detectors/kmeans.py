"""Score each patch by its distance to the nearest normal cluster center."""

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans

from ._common import flatten_patches
from .team_distance import TeamNearestBankDetector


@dataclass
class KMeansDetector:
    model: KMeans

    @classmethod
    def fit(
        cls, training_patches: np.ndarray, clusters: int, seed: int, *, team_protocol: bool = False
    ) -> "KMeansDetector | TeamNearestBankDetector":
        if not 1 <= clusters <= len(training_patches):
            raise ValueError("The number of clusters must be between 1 and the number of training patches.")

        model = KMeans(
            n_clusters=clusters,
            n_init=1 if team_protocol else 10,
            max_iter=100 if team_protocol else 300,
            tol=1e-4,
            random_state=seed,
            algorithm="lloyd",
        )
        if team_protocol:
            model.fit(np.asarray(training_patches, dtype=np.float32))
            return TeamNearestBankDetector.fit(model.cluster_centers_, neighbors=1)
        model.fit(training_patches)
        # Scoring uses only the cluster centers, so discard the training assignments.
        del model.labels_
        return cls(model)

    @property
    def storage_bytes(self) -> int:
        return self.model.cluster_centers_.nbytes

    def score(self, feature_map: np.ndarray) -> np.ndarray:
        patches = flatten_patches(feature_map, self.model.n_features_in_)
        distances = self.model.transform(patches).min(axis=1)
        return distances.reshape(feature_map.shape[:2]).astype(np.float32, copy=False)
