
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np


ArrayLike = np.ndarray
DistanceFn = Callable[[ArrayLike, ArrayLike], ArrayLike]


# ========== Q1: Distance computation functions for K-means ==========
def euclidean_distance(samples: ArrayLike, centroid: ArrayLike) -> ArrayLike:
    """Compute Euclidean distance between each row in samples and centroid.
    Used in Q1 to compare SSE, Q2 for accuracy, Q3 for convergence, Q4 for stop conditions."""
    diff = samples - centroid
    return np.linalg.norm(diff, axis=1)

def cosine_distance(samples: ArrayLike, centroid: ArrayLike) -> ArrayLike:
    """Compute 1 - cosine similarity between samples and centroid.
    Used in Q1 to compare SSE, Q2 for accuracy, Q3 for convergence, Q4 for stop conditions."""
    centroid_norm = np.linalg.norm(centroid)
    if centroid_norm == 0:
        centroid_norm = 1e-12

    sample_norms = np.linalg.norm(samples, axis=1)
    sample_norms = np.where(sample_norms == 0, 1e-12, sample_norms)

    similarity = (samples @ centroid) / (sample_norms * centroid_norm)
    similarity = np.clip(similarity, -1.0, 1.0)
    return 1.0 - similarity

def generalized_jaccard_distance(samples: ArrayLike, centroid: ArrayLike) -> ArrayLike:
    """Compute 1 - generalized Jaccard similarity between samples and centroid.
    Used in Q1 to compare SSE, Q2 for accuracy, Q3 for convergence, Q4 for stop conditions."""
    minima = np.minimum(samples, centroid)
    maxima = np.maximum(samples, centroid)

    denom = maxima.sum(axis=1)
    denom = np.where(denom == 0, 1e-12, denom)

    similarity = minima.sum(axis=1) / denom
    similarity = np.clip(similarity, 0.0, 1.0)
    return 1.0 - similarity


# ========== Q1, Q2, Q3, Q4: Core K-means implementation ==========
@dataclass
class KMeans:
    """K-means implementation with pluggable distance metrics.
    Supports all three stop criteria for Q3 and Q4."""

    n_clusters: int
    distance_fn: DistanceFn
    max_iter: int = 500  # Q3, Q4: Maximum preset iterations (stop condition 3)
    tol: float = 1e-4  # Q3, Q4: Tolerance for centroid stabilization (stop condition 1)
    random_state: int | None = None
    sse_increase_tol: float = 1e-6  # Q3, Q4: Tolerance for SSE increase (stop condition 2)
    n_iter_: int = field(init=False, default=0)  # Q3: Tracks number of iterations to convergence
    stop_reason_: str | None = field(init=False, default=None)  # Q3: Records which stop condition triggered
    cluster_centers_: ArrayLike | None = field(init=False, default=None)
    labels_: ArrayLike | None = field(init=False, default=None)  # Q2: Cluster assignments for accuracy
    inertia_: float | None = field(init=False, default=None)  # Q1: SSE for comparison

    def __post_init__(self) -> None:
        if self.n_clusters <= 0:
            raise ValueError("n_clusters must be positive")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")

        self._rng = np.random.default_rng(self.random_state)

    def _init_centroids(self, samples: ArrayLike) -> ArrayLike:
        indices = self._rng.choice(len(samples), self.n_clusters, replace=False)
        return samples[indices].copy()

    def _assign_clusters(self, samples: ArrayLike, centroids: ArrayLike) -> Tuple[ArrayLike, ArrayLike]:
        distances = np.empty((len(samples), self.n_clusters), dtype=np.float64)
        for idx, centroid in enumerate(centroids):
            distances[:, idx] = self.distance_fn(samples, centroid)

        cluster_indices = np.argmin(distances, axis=1)
        min_distances = distances[np.arange(len(samples)), cluster_indices]
        return cluster_indices, min_distances

    def fit(self, samples: ArrayLike) -> "KMeans":
        samples = np.asarray(samples, dtype=np.float64)
        if samples.ndim != 2:
            raise ValueError("Input samples must be a 2D array")

        centroids = self._init_centroids(samples)
        prev_state: Dict[str, Any] | None = None
        prev_sse: float | None = None
        self.stop_reason_ = "max_iter"

        for iteration in range(1, self.max_iter + 1):
            labels, distances = self._assign_clusters(samples, centroids)
            sse = float(np.sum(distances ** 2))  # Q1: Calculate SSE each iteration

            # Q3, Q4: STOP CONDITION 2 - SSE value increases in next iteration
            if prev_sse is not None and sse > prev_sse + self.sse_increase_tol:
                if prev_state is not None:
                    centroids = prev_state["centroids"]
                    labels = prev_state["labels"]
                    distances = prev_state["distances"]
                    sse = prev_state["sse"]
                    self.n_iter_ = prev_state["iteration"]
                else:
                    self.n_iter_ = iteration - 1
                self.stop_reason_ = "sse_increase"
                break

            new_centroids = centroids.copy()
            for idx in range(self.n_clusters):
                members = samples[labels == idx]
                if members.size == 0:
                    # Re-seed empty clusters with random samples to avoid dead clusters.
                    new_centroids[idx] = samples[self._rng.integers(len(samples))]
                else:
                    new_centroids[idx] = members.mean(axis=0)

            shift = np.linalg.norm(new_centroids - centroids, axis=1).max()

            prev_state = {
                "centroids": centroids.copy(),
                "labels": labels.copy(),
                "distances": distances.copy(),
                "sse": sse,
                "iteration": iteration,
            }
            prev_sse = sse

            # Q3, Q4: STOP CONDITION 1 - No change in centroid position
            if shift <= self.tol:
                centroids = new_centroids
                labels, distances = self._assign_clusters(samples, centroids)
                sse = float(np.sum(distances ** 2))
                self.n_iter_ = iteration
                self.stop_reason_ = "stabilized_centroids"
                break

            centroids = new_centroids

            # Q3, Q4: STOP CONDITION 3 - Maximum preset value of iteration is complete
            if iteration == self.max_iter:
                labels, distances = self._assign_clusters(samples, centroids)
                sse = float(np.sum(distances ** 2))
                self.n_iter_ = self.max_iter
                self.stop_reason_ = "max_iter"

        self.cluster_centers_ = centroids
        self.labels_ = labels
        self.inertia_ = sse
        return self

    def fit_predict(self, samples: ArrayLike) -> ArrayLike:
        self.fit(samples)
        if self.labels_ is None:
            raise RuntimeError("Model has not been fitted")
        return self.labels_


def load_dataset() -> Tuple[ArrayLike, ArrayLike, int]:
    base_path = Path(__file__).resolve().parent
    data_path = base_path / "kmeans_data" / "data.csv"
    label_path = base_path / "kmeans_data" / "label.csv"

    data = np.loadtxt(data_path, delimiter=",", dtype=np.float32)
    labels = np.loadtxt(label_path, delimiter=",", dtype=np.int32)
    k = int(np.unique(labels).size)
    return data, labels, k


# ========== Q2: Majority vote labeling for accuracy calculation ==========
def compute_majority_label_map(
    cluster_assignments: ArrayLike, true_labels: ArrayLike, n_clusters: int
) -> ArrayLike:
    """Q2: Label each cluster using the majority vote label of the data points in that cluster.
    This converts unsupervised clusters into pseudo-labels for predictive accuracy computation."""

    cluster_assignments = cluster_assignments.astype(np.int32)
    true_labels = true_labels.astype(np.int32)

    global_majority = int(np.bincount(true_labels).argmax())
    mapping = np.full(n_clusters, global_majority, dtype=np.int32)

    for idx in range(n_clusters):
        members = true_labels[cluster_assignments == idx]
        if len(members) == 0:
            continue
        counts = np.bincount(members)
        mapping[idx] = int(np.argmax(counts))

    return mapping


def _assign_clusters_np(
    samples: ArrayLike, centroids: ArrayLike, distance_fn: DistanceFn
) -> Tuple[ArrayLike, ArrayLike]:
    """Vectorized helper to assign samples to the nearest centroid."""

    distances = np.empty((samples.shape[0], centroids.shape[0]), dtype=np.float64)
    for idx, centroid in enumerate(centroids):
        distances[:, idx] = distance_fn(samples, centroid)

    cluster_indices = np.argmin(distances, axis=1)
    min_distances = distances[np.arange(len(samples)), cluster_indices]
    return cluster_indices, min_distances


# ========== Q4: Run K-means with individual stop conditions ==========
def run_with_stop_condition(
    distance_name: str,
    distance_fn: DistanceFn,
    samples: ArrayLike,
    labels: ArrayLike,
    k: int,
    stop_condition: str,
    condition_label: str,
    preset_iterations: int,
    max_iter: int = 500,
    tol: float = 1e-4,
    random_state: int = 42,
    sse_increase_tol: float = 1e-6,
    initial_centroids: ArrayLike | None = None,
) -> Dict[str, float | int | str]:
    """Q4: Run K-means under one specific termination condition to compare SSEs.
    Tests each of the three stop criteria independently."""

    samples = np.asarray(samples, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    rng = np.random.default_rng(random_state)

    if initial_centroids is not None:
        centroids = np.asarray(initial_centroids, dtype=np.float64).copy()
    else:
        idx = rng.choice(len(samples), k, replace=False)
        centroids = samples[idx].copy()

    prev_state: Dict[str, Any] | None = None
    prev_sse: float | None = None
    stop_reason = "max_iter"
    iterations = 0

    start = time.perf_counter()

    for iteration in range(1, max_iter + 1):
        assignments, distances = _assign_clusters_np(samples, centroids, distance_fn)
        sse = float(np.sum(distances ** 2))

        if (
            stop_condition == "sse_increase"
            and prev_sse is not None
            and sse > prev_sse + sse_increase_tol
        ):
            if prev_state is not None:
                centroids = prev_state["centroids"]
                assignments = prev_state["assignments"]
                distances = prev_state["distances"]
                sse = prev_state["sse"]
                iterations = prev_state["iteration"]
            else:
                iterations = max(iteration - 1, 1)
            stop_reason = "sse_increase"
            break

        new_centroids = centroids.copy()
        for idx in range(k):
            members = samples[assignments == idx]
            if members.size == 0:
                new_centroids[idx] = samples[rng.integers(len(samples))]
            else:
                new_centroids[idx] = members.mean(axis=0)

        shift = np.linalg.norm(new_centroids - centroids, axis=1).max()

        prev_state = {
            "centroids": centroids.copy(),
            "assignments": assignments.copy(),
            "distances": distances.copy(),
            "sse": sse,
            "iteration": iteration,
        }
        prev_sse = sse

        centroids = new_centroids
        iterations = iteration

        if stop_condition == "centroid" and shift <= tol:
            assignments, distances = _assign_clusters_np(samples, centroids, distance_fn)
            sse = float(np.sum(distances ** 2))
            stop_reason = "stabilized_centroids"
            break

        if stop_condition == "max_iter" and iteration >= preset_iterations:
            assignments, distances = _assign_clusters_np(samples, centroids, distance_fn)
            sse = float(np.sum(distances ** 2))
            stop_reason = "max_iter"
            iterations = preset_iterations
            break

        if stop_condition == "sse_increase" and iteration == max_iter:
            stop_reason = "max_iter"

    else:
        # Loop completed without explicit break.
        assignments, distances = _assign_clusters_np(samples, centroids, distance_fn)
        sse = float(np.sum(distances ** 2))
        iterations = max_iter

    elapsed = time.perf_counter() - start

    majority_mapping = compute_majority_label_map(assignments, labels, k)
    predicted = majority_mapping[assignments]
    accuracy = float(np.mean(predicted == labels))

    return {
        "metric": distance_name,
        "condition_key": stop_condition,
        "condition_label": condition_label,
        "sse": sse,  # Q4: SSE for this specific stop condition
        "iterations": iterations,
        "stop_reason": stop_reason,
        "time_seconds": elapsed,
        "accuracy": accuracy,
    }


# ========== Q4: Compare SSE across three terminating conditions ==========
def compare_stop_conditions(
    samples: ArrayLike,
    labels: ArrayLike,
    k: int,
    distance_functions: Dict[str, DistanceFn],
    preset_iterations: int = 100,
    max_iter: int = 500,
    tol: float = 1e-4,
    random_state: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Q4: Compare the SSEs with respect to the three terminating conditions:
    1. No change in centroid position
    2. SSE value increases in next iteration
    3. Maximum preset value of iteration is complete"""

    condition_labels = {
        "centroid": "Centroid shift ≤ tol",  # Q4 Stop Condition 1
        "sse_increase": "SSE increases on next iteration",  # Q4 Stop Condition 2
        "max_iter": f"Max iterations ({preset_iterations})",  # Q4 Stop Condition 3
    }

    rng = np.random.default_rng(random_state)
    outputs: Dict[str, Dict[str, Any]] = {
        key: {"label": label, "results": []} for key, label in condition_labels.items()
    }

    samples = np.asarray(samples, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)

    for metric_name, distance_fn in distance_functions.items():
        init_indices = rng.choice(len(samples), k, replace=False)
        base_centroids = samples[init_indices].copy()

        for key, label in condition_labels.items():
            result = run_with_stop_condition(
                distance_name=metric_name,
                distance_fn=distance_fn,
                samples=samples,
                labels=labels,
                k=k,
                stop_condition=key,
                condition_label=label,
                preset_iterations=preset_iterations,
                max_iter=max_iter,
                tol=tol,
                random_state=random_state,
                initial_centroids=base_centroids,
            )
            outputs[key]["results"].append(result)

    return outputs


# ========== Q1, Q2, Q3: Main experiment runner ==========
def run_experiment(
    distance_name: str,
    distance_fn: DistanceFn,
    samples: ArrayLike,
    labels: ArrayLike,
    k: int,
    max_iter: int = 500,
) -> Dict[str, float | int | str]:
    """Q1, Q2, Q3: Run K-means with compound stop criteria and collect all metrics."""
    model = KMeans(
        n_clusters=k,
        distance_fn=distance_fn,
        max_iter=max_iter,
        tol=1e-4,
        random_state=42,
    )
    start = time.perf_counter()
    model.fit(samples)
    elapsed = time.perf_counter() - start  # Q3: Measure convergence time
    if model.inertia_ is None or model.labels_ is None:
        raise RuntimeError("KMeans.run_experiment: required attributes not set after fit")

    cluster_assignments = model.labels_.astype(np.int32)
    majority_mapping = compute_majority_label_map(cluster_assignments, labels, k)  # Q2: Majority vote
    predicted_labels = majority_mapping[cluster_assignments]
    accuracy = float(np.mean(predicted_labels == labels))  # Q2: Compute predictive accuracy

    return {
        "metric": distance_name,
        "sse": model.inertia_,  # Q1: SSE for comparison
        "iterations": model.n_iter_,  # Q3: Number of iterations required
        "accuracy": accuracy,  # Q2: Predictive accuracy
        "time_seconds": elapsed,  # Q3: Time to converge
        "stop_reason": model.stop_reason_ or "unknown",  # Q3: Which stop condition triggered
    }


# ========== Q1, Q2, Q3: Compare all three distance metrics ==========
def compare_distance_metrics(
    samples: ArrayLike,
    labels: ArrayLike,
    k: int,
    distance_functions: Dict[str, DistanceFn],
    max_iter: int = 500,
) -> list[Dict[str, float | int | str]]:
    """Q1, Q2, Q3: Run K-means for Euclidean, Cosine, and Jaccard to compare:
    - Q1: SSEs (which method is better for cluster cohesion)
    - Q2: Accuracies (which metric is better for prediction)
    - Q3: Iterations and times (which method requires more to converge)"""

    results: list[Dict[str, float | int | str]] = []
    for name, fn in distance_functions.items():
        print(f"Running K-means with {name} distance...")
        res = run_experiment(name, fn, samples, labels, k, max_iter=max_iter)
        results.append(res)
    return results


# ========== Main driver: runs all experiments for Q1-Q5 ==========
def main() -> None:
    samples, labels, k = load_dataset()

    distance_functions: Dict[str, DistanceFn] = {
        "Euclidean": euclidean_distance,
        "Cosine": cosine_distance,
        "Jaccard": generalized_jaccard_distance,
    }

    # Q1, Q2, Q3: Run with compound stop criteria
    results = compare_distance_metrics(samples, labels, k, distance_functions)

    # Q1: Compare SSEs
    print("\nSSE comparison (lower is better):")
    for res in results:
        print(
            f"- {res['metric']:>8}: SSE={res['sse']:.4f}, iterations={int(res['iterations'])}, "
            f"stop={res['stop_reason']}"
        )

    # Q2: Compare accuracies
    print("\nPredictive accuracy (higher is better):")
    for res in results:
        print(f"- {res['metric']:>8}: accuracy={float(res['accuracy']):.4%}")

    # Q3: Compare convergence times
    print("\nConvergence time (seconds):")
    for res in results:
        print(f"- {res['metric']:>8}: time={float(res['time_seconds']):.4f}s")

    # Summary answers for Q1, Q2, Q3
    best_sse = min(results, key=lambda item: float(item["sse"]))
    best_accuracy = max(results, key=lambda item: float(item["accuracy"]))
    slowest_iterations = max(results, key=lambda item: int(item["iterations"]))
    slowest_time = max(results, key=lambda item: float(item["time_seconds"]))

    print(
        f"\nBest metric by SSE: {best_sse['metric']} (SSE={float(best_sse['sse']):.4f})"  # Q1 answer
    )
    print(
        f"Best metric by accuracy: {best_accuracy['metric']} ({float(best_accuracy['accuracy']):.4%})"  # Q2 answer
    )
    print(
        f"Most iterations required: {slowest_iterations['metric']} (iterations={int(slowest_iterations['iterations'])})"  # Q3 answer
    )
    print(
        f"Longest wall-clock time: {slowest_time['metric']} (time={float(slowest_time['time_seconds']):.4f}s)"  # Q3 answer
    )

    # Q4: Compare SSE across three terminating conditions
    stop_comparisons = compare_stop_conditions(
        samples, labels, k, distance_functions, preset_iterations=100
    )

    print("\nQ4: SSE by termination condition:")
    for condition_key, payload in stop_comparisons.items():
        print(f"\nCondition: {payload['label']}")
        for res in payload["results"]:
            print(
                f"- {res['metric']:>8}: SSE={float(res['sse']):.4f}, iterations={int(res['iterations'])}, "
                f"stop={res['stop_reason']}, time={float(res['time_seconds']):.4f}s"
            )
    
    # Q5: Summary observations documented in accompanying report (kmeansclustering.docx)


if __name__ == "__main__":
    main()
