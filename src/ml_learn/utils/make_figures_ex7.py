"""Generate the figures for the ex7 K-means and PCA notes."""

from pathlib import Path
from typing import Final

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import scipy.io as si
from matplotlib.axes import Axes  # noqa: TC002

type Matrix = npt.NDArray[np.float64]

ROOT: Final = Path(__file__).resolve().parents[3]
DATA_DIR: Final = ROOT / "data" / "ex7"
OUTPUT_DIR: Final = ROOT / "data" / "ex7" / "images"

CLUSTER_COLORS: Final = [
    "#1f77b4",
    "#e6b800",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#17becf",
    "#8c564b",
    "#e377c2",
]
RNG_SEED: Final = 89
TOY_K: Final = 3
IMAGE_K: Final = 16
FACE_SIDE: Final = 32
FACE_K: Final = 100
FACE_COMPONENTS: Final = 36


def find_closest_centroids(X: Matrix, centroids: Matrix) -> npt.NDArray[np.int64]:
    """Return the index of the closest centroid for every example."""
    distances = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    return np.argmin(distances, axis=1)


def compute_centroids(X: Matrix, idx: npt.NDArray[np.int64], k: int) -> Matrix:
    """Return the mean of the examples assigned to each centroid."""
    centroids = np.zeros((k, X.shape[1]))
    for j in range(k):
        members = X[idx == j]
        if members.size:
            centroids[j] = members.mean(axis=0)
    return centroids


def kmeans_init_centroids(X: Matrix, k: int, rng: np.random.Generator) -> Matrix:
    """Pick k distinct examples as the initial centroids."""
    order = rng.permutation(X.shape[0])
    return X[order[:k]].copy()


def run_kmeans(
    X: Matrix, initial_centroids: Matrix, max_iters: int
) -> tuple[Matrix, npt.NDArray[np.int64], list[Matrix]]:
    """Run K-means and return the final centroids, assignments and history."""
    centroids = np.asarray(initial_centroids, dtype=np.float64)
    k = centroids.shape[0]
    history = [centroids.copy()]
    idx = np.zeros(X.shape[0], dtype=np.int64)
    for _ in range(max_iters):
        idx = find_closest_centroids(X, centroids)
        centroids = compute_centroids(X, idx, k)
        history.append(centroids.copy())
    idx = find_closest_centroids(X, centroids)
    return centroids, idx, history


def normalize_features(X: Matrix) -> tuple[Matrix, Matrix, Matrix]:
    """Subtract the mean and divide by the standard deviation of each feature."""
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    return (X - mu) / sigma, mu, sigma


def pca(X: Matrix) -> tuple[Matrix, npt.NDArray[np.float64]]:
    """Compute the covariance matrix and its SVD."""
    m = X.shape[0]
    sigma = X.T @ X / m
    u, s, _ = np.linalg.svd(sigma)
    return u, s


def project_data(X: Matrix, U: Matrix, k: int) -> Matrix:
    """Project X onto the top k principal components."""
    return X @ U[:, :k]


def recover_data(Z: Matrix, U: Matrix, k: int) -> Matrix:
    """Reconstruct an approximation of X from its projection Z."""
    return Z @ U[:, :k].T


def draw_line(ax: Axes, p1: npt.ArrayLike, p2: npt.ArrayLike, **kwargs: object) -> None:
    """Draw a line segment between two 2-D points."""
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], **kwargs)  # type: ignore[index]


def save_figure(fig: mpl.figure.Figure, name: str, *, dpi: int = 130) -> None:
    """Save a figure to the ex7 images directory and close it."""
    fig.savefig(OUTPUT_DIR / name, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_kmeans_figures() -> None:
    """Create the toy-dataset K-means figures."""
    X = np.asarray(si.loadmat(DATA_DIR / "ex7data2.mat")["X"], dtype=np.float64)
    initial = np.array([[3.0, 3.0], [6.0, 2.0], [8.0, 5.0]])
    idx = find_closest_centroids(X, initial)

    fig, ax = plt.subplots(figsize=(6, 4.6))
    for j in range(TOY_K):
        ax.plot(
            X[idx == j, 0],
            X[idx == j, 1],
            ".",
            color=CLUSTER_COLORS[j],
            ms=5,
        )
    ax.plot(initial[:, 0], initial[:, 1], "xk", ms=9, mew=2)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title("Closest centroids after initialization")
    save_figure(fig, "ex7_fig_kmeans_assignments.png")

    _, idx, history = run_kmeans(X, initial, 10)
    fig, ax = plt.subplots(figsize=(6, 4.6))
    for j in range(TOY_K):
        ax.plot(
            X[idx == j, 0],
            X[idx == j, 1],
            ".",
            color=CLUSTER_COLORS[j],
            ms=5,
        )
        path = np.array([step[j] for step in history])
        ax.plot(path[:, 0], path[:, 1], "x-", color="black", lw=1.1, ms=6, mew=1.4)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title("K-means progress, iteration 10")
    save_figure(fig, "ex7_fig_kmeans_progress.png")


def make_compression_figures() -> None:
    """Create the bird-image compression figures."""
    A = np.asarray(si.loadmat(DATA_DIR / "bird_small.mat")["A"], dtype=np.float64) / 255.0
    X = A.reshape(-1, 3)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(A)
    ax.axis("off")
    ax.set_title("Original 128 x 128 image")
    save_figure(fig, "ex7_fig_bird_original.png")

    rng = np.random.default_rng(RNG_SEED)
    centroids, _, _ = run_kmeans(X, kmeans_init_centroids(X, IMAGE_K, rng), 10)
    idx = find_closest_centroids(X, centroids)
    X_recovered = centroids[idx].reshape(A.shape)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    axes[0].imshow(A)
    axes[0].set_title("Original")
    axes[1].imshow(X_recovered)
    axes[1].set_title(f"Reconstructed with K = {IMAGE_K}")
    for ax in axes:
        ax.axis("off")
    save_figure(fig, "ex7_fig_bird_reconstructed.png")


def make_pca_figures() -> None:
    """Create the 2-D PCA figures."""
    X = np.asarray(si.loadmat(DATA_DIR / "ex7data1.mat")["X"], dtype=np.float64)
    X_norm, mu, _ = normalize_features(X)
    U, S = pca(X_norm)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(X[:, 0], X[:, 1], "bo", ms=5)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title("Example Dataset 1")
    save_figure(fig, "ex7_fig_pca_data.png")

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(X[:, 0], X[:, 1], "bo", ms=5)
    for scale, component in zip(S, U.T, strict=True):
        direction = 1.5 * scale * component
        draw_line(ax, mu - direction, mu + direction, lw=2, color="black")
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title("Computed eigenvectors")
    save_figure(fig, "ex7_fig_pca_eigenvectors.png")

    Z = project_data(X_norm, U, 1)
    X_rec = recover_data(Z, U, 1)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(X_norm[:, 0], X_norm[:, 1], "bo", ms=5, label="Original")
    ax.plot(X_rec[:, 0], X_rec[:, 1], "ro", ms=5, label="Projected")
    for i in range(X_norm.shape[0]):
        draw_line(ax, X_norm[i], X_rec[i], color="black", ls="--", lw=0.8)
    ax.set_xlim(-4, 3)
    ax.set_ylim(-4, 3)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title("Normalized and projected data")
    ax.legend(loc="upper left", frameon=False)
    save_figure(fig, "ex7_fig_pca_projection.png")


def face_grid(axes: npt.NDArray[np.object_], X: Matrix, start: int = 0) -> None:
    """Fill a grid of axes with consecutive face images."""
    for ax, row in zip(axes.ravel(), X[start:], strict=False):
        ax.imshow(row.reshape(FACE_SIDE, FACE_SIDE, order="F"), cmap="gray")
        ax.axis("off")


def make_face_figures() -> None:
    """Create the face-dataset and reconstruction figures."""
    X = np.asarray(si.loadmat(DATA_DIR / "ex7faces.mat")["X"], dtype=np.float64)
    X_norm, mu, sigma = normalize_features(X)
    U, S = pca(X_norm)

    fig, axes = plt.subplots(10, 10, figsize=(7, 7.3))
    face_grid(axes, X)
    fig.subplots_adjust(hspace=0, wspace=0)
    fig.suptitle("Faces dataset (first 100)", y=0.92)
    save_figure(fig, "ex7_fig_faces.png")

    fig, axes = plt.subplots(6, 6, figsize=(5.2, 5.4))
    face_grid(axes, U.T[:FACE_COMPONENTS])
    fig.subplots_adjust(hspace=0, wspace=0)
    fig.suptitle(f"Top {FACE_COMPONENTS} principal components", y=0.93)
    save_figure(fig, "ex7_fig_face_components.png")

    Z = project_data(X_norm, U, FACE_K)
    X_rec = recover_data(Z, U, FACE_K)
    original = X_norm * sigma + mu
    reconstructed = X_rec * sigma + mu

    fig, axes = plt.subplots(10, 20, figsize=(13.5, 6.6))
    face_grid(axes[:, :10], original)
    face_grid(axes[:, 10:], reconstructed)
    fig.subplots_adjust(hspace=0, wspace=0)
    fig.text(0.28, 0.94, "Original", ha="center", fontsize=13)
    fig.text(0.76, 0.94, f"Reconstructed with K = {FACE_K}", ha="center", fontsize=13)
    save_figure(fig, "ex7_fig_face_reconstruction.png")

    kept = float(np.sum(S[:FACE_K]) / np.sum(S))
    print(f"faces: {FACE_K} components keep {kept:.4f} of the variance")
    print(f"faces: 95% needs {int(np.flatnonzero(np.cumsum(S / S.sum()) > 0.95)[0]) + 1}")


def make_pixel_figures() -> None:
    """Create the 3-D pixel cloud and its 2-D PCA view."""
    A = np.asarray(si.loadmat(DATA_DIR / "bird_small.mat")["A"], dtype=np.float64) / 255.0
    X = A.reshape(-1, 3)
    rng = np.random.default_rng(RNG_SEED)
    _, idx, _ = run_kmeans(X, kmeans_init_centroids(X, IMAGE_K, rng), 10)
    cmap = mpl.colormaps["tab20"]
    colors = cmap(np.arange(IMAGE_K) % 20)

    fig = plt.figure(figsize=(6.4, 5.4))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=colors[idx], s=1, alpha=0.6)
    ax.set_xlabel("Red")
    ax.set_ylabel("Green")
    ax.set_zlabel("Blue")
    ax.set_title("Pixel colors in RGB space")
    save_figure(fig, "ex7_fig_pixels_3d.png")

    X_norm, _, _ = normalize_features(X)
    U, _ = pca(X_norm)
    Z = project_data(X_norm, U, 2)
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.scatter(Z[:, 0], Z[:, 1], c=colors[idx], s=1, alpha=0.6)
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title("2-D visualization produced by PCA")
    save_figure(fig, "ex7_fig_pixels_2d.png")


def main() -> None:
    """Generate all ex7 figures."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    make_kmeans_figures()
    make_compression_figures()
    make_pca_figures()
    make_face_figures()
    make_pixel_figures()


if __name__ == "__main__":
    main()
