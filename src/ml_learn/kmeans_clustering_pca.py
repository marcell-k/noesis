"""K-means clustering and principal component analysis (PCA)."""

from typing import TYPE_CHECKING
lazy from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from matplotlib.figure import Figure, SubFigure

type Vector = NDArray[np.float64]
type Matrix = NDArray[np.float64]
type Labels = NDArray[np.intp]

rng = np.random.default_rng(89)

plt.rcParams["axes.formatter.limits"] = [-3, 3]
plt.rcParams["font.size"] = 12
plt.rcParams["axes.labelsize"] = 12

# NOTE: all paths are relative, run from the repo root.
# TODO: script runs on import, no main() guard.


# --- 1. K-means Clustering ---
# --- 1.1 Implementing K-means ---
def find_closest_centroids(X: Matrix, centroids: Matrix | Sequence[Vector]) -> Labels:
    """Return the index of the nearest centroid (squared Euclidean) for each row of X."""
    dist = np.stack([np.sum((X - c) ** 2, axis=1) for c in centroids], axis=1)
    return np.argmin(dist, axis=1)


def compute_centroids(X: Matrix, idx: Labels, previous: Matrix | Sequence[Vector]) -> Matrix:
    """Return the mean of the points assigned to each centroid; empty cluster keeps its old one."""
    centroids = np.zeros((len(previous), X.shape[1]))
    for j, old in enumerate(previous):
        members = X[idx == j]
        centroids[j] = members.mean(axis=0) if len(members) else old
    return centroids


def distortion(X: Matrix, centroids: Matrix, idx: Labels) -> float:
    """Return K-means cost J, the mean squared distance of points to their centroid."""
    return float(np.mean(np.sum((X - centroids[idx]) ** 2, axis=1)))


mat = np.load("data/kmeans_clustering_pca/kmeans_toy.npz")
X = mat["X"]

# --- 1.1.1 Find closest centroids ---
K = 3
initial_centroids = [np.array([3, 3]), np.array([6, 2]), np.array([8, 5])]

idx = find_closest_centroids(X, initial_centroids)
print(idx[:3])  # expect [0 2 1]
for ii in range(K):
    plt.plot(X[idx == ii, 0], X[idx == ii, 1], ".")
    plt.plot(
        initial_centroids[ii][0],
        initial_centroids[ii][1],
        "xk",
        mew=2,
        label="centroid" if ii == 0 else None,
    )
plt.title("Points assigned to initial centroids")
plt.xlabel("x1")
plt.ylabel("x2")
plt.legend()
plt.show()

# --- 1.1.2 Computing the centroid means ---
centroids = compute_centroids(X, idx, initial_centroids)
print(centroids)  # expect (2.428, 3.158), (5.814, 2.634), (7.119, 3.617)


# --- 1.2 K-means on example data set ---
def run_kmeans(
    X: Matrix,
    initial_centroids: Matrix | Sequence[Vector],
    max_iters: int,
    *,
    plot_progress: bool = True,
) -> tuple[Matrix, Labels]:
    """Alternate assignment and update max_iters times; return centroids and final labels."""
    centroids = np.asarray(initial_centroids, dtype=np.float64)
    history = [centroids]

    for _ in range(max_iters):
        idx = find_closest_centroids(X, centroids)
        centroids = compute_centroids(X, idx, centroids)
        history.append(centroids)

    # labels for the FINAL centroids; the loop's idx is one update behind
    idx = find_closest_centroids(X, centroids)

    if plot_progress:
        for j in range(len(centroids)):
            path = np.array([h[j] for h in history])
            plt.plot(path[:, 0], path[:, 1], "x-", color="k", mew=2)
        for j in range(len(centroids)):
            plt.plot(X[idx == j, 0], X[idx == j, 1], ".")
        plt.title("K-means trajectories")
        plt.xlabel("x1")
        plt.ylabel("x2")

    return centroids, idx


max_iters = 10
centroids, idx = run_kmeans(X, initial_centroids, max_iters)
print(centroids)  # expect (1.954, 5.026), (3.044, 1.015), (6.034, 3.001)
plt.show()


# --- 1.3 Random Initialization ---
def kmeans_init_centroids(X: Matrix, K: int) -> Matrix:
    """Pick K distinct random rows of X as starting centroids."""
    return X[rng.permutation(X.shape[0])[:K]]


# Several random starts, keep the lowest distortion:
# best = min(
#     (run_kmeans(X, kmeans_init_centroids(X, K), 20, plot_progress=False) for _ in range(10)),
#     key=lambda r: distortion(X, *r),
# )

# --- 1.4 Image compression with K-means ---
mat = np.load("data/kmeans_clustering_pca/bird_small.npz")
A = mat["A"] / 255  # (128, 128, 3)
X_pix = A.reshape(-1, 3)  # (16384, 3), one RGB point per pixel

K = 16  # was 20, the exercise and the notes use 16
max_iters = 100

centroids_pix, idx_pix = run_kmeans(
    X_pix, kmeans_init_centroids(X_pix, K), max_iters, plot_progress=False
)

# replace each pixel by its centroid color
X_recovered = centroids_pix[idx_pix].reshape(A.shape)

fig = plt.figure(figsize=(8, 4))
ax1 = fig.add_subplot(121)
ax1.imshow(A, extent=(0, 1, 0, 1))
ax1.set_title("Original")
ax1.axis("off")
ax2 = fig.add_subplot(122)
ax2.imshow(X_recovered, extent=(0, 1, 0, 1))
ax2.set_title("Recovered")
ax2.axis("off")
fig.suptitle("K-means image compression (K = 16)")
plt.show()


# --- 2 Principal Component Analysis ---
# --- 2.1 Example Dataset ---
mat = np.load("data/kmeans_clustering_pca/pca_toy.npz")
X = mat["X"]


# --- 2.2 Implementing PCA ---
def normalize_features(X: Matrix) -> tuple[Matrix, Vector, Vector]:
    """Scale columns to zero mean, unit std; return scaled X, mean, std."""
    # NOTE: ddof=0 here, course Octave std uses ddof=1; values differ slightly (1.496 vs 1.481).
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    return (X - mu) / sigma, mu, sigma


def pca(X: Matrix) -> tuple[Matrix, Vector]:
    """Return principal components (columns of U) and their variances from the covariance SVD."""
    Sigma = X.T @ X / X.shape[0]
    U, S, _ = np.linalg.svd(Sigma)
    return U, S


def draw_line(p1: Vector, p2: Vector, *args: str, **kwargs: object) -> None:
    """Draw a line segment from p1 to p2."""
    plt.plot([p1[0], p2[0]], [p1[1], p2[1]], *args, **kwargs)


X_norm, mu, sigma = normalize_features(X)
U, S = pca(X_norm)

# NOTE: U and S live in normalized space but are drawn from mu on raw data (as the course does),
# so the lines only show direction, not exact scale.
plt.figure(figsize=(5, 5))
plt.plot(X[:, 0], X[:, 1], "bo")
draw_line(mu, mu + 1.5 * S[0] * U[:, 0], lw=2, color="k")
draw_line(mu, mu + 1.5 * S[1] * U[:, 1], lw=2, color="k")
plt.title("Principal component directions")
plt.xlabel("x1")
plt.ylabel("x2")
plt.xlim(0.5, 7)
plt.show()

print(U[0, 0], U[1, 0])  # expect -0.707 -0.707 (sign is arbitrary)


# --- 2.3 Dimensionality Reduction with PCA ---
def project_data(X: Matrix, U: Matrix, K: int) -> Matrix:
    """Project X onto the first K principal components."""
    return X @ U[:, :K]


def recover_data(Z: Matrix, U: Matrix, K: int) -> Matrix:
    """Map projected data Z back to the original space (approximation)."""
    return Z @ U[:, :K].T


# --- 2.3.1 Projecting the data onto principal components ---
K = 1
Z = project_data(X_norm, U, K)
print(Z.shape, Z[0])  # expect (50, 1) [1.49631261]

# --- 2.3.2 Reconstructing an approximation of the data ---
X_rec = recover_data(Z, U, K)
print(X_rec[0])  # expect [-1.05805279 -1.05805279]

# --- 2.3.3 Visualizing projections ---
plt.figure(figsize=(5, 5))
plt.plot(X_norm[:, 0], X_norm[:, 1], "bo", label="Original")
plt.plot(X_rec[:, 0], X_rec[:, 1], "ro", label="Reconstruction")
for ii in range(X_norm.shape[0]):
    draw_line(X_norm[ii], X_rec[ii], "--k", label="Projection" if ii == 0 else None)
plt.title("PCA projection onto 1 component")
plt.xlabel("x1")
plt.ylabel("x2")
plt.xlim(-4, 3)
plt.ylim(-4, 3)
plt.legend()
plt.show()


# --- 2.4 Face Image Dataset ---
def display_data(
    X: Matrix,
    nrows: int = 10,
    ncols: int = 10,
    fig: Figure | SubFigure | None = None,
    title: str | None = None,
) -> None:
    """Show the first nrows * ncols rows of X as square images (column-major pixels)."""
    side = int(np.sqrt(X.shape[1]))
    if fig is None:
        fig = plt.figure(figsize=(ncols, nrows))
    axarr = fig.subplots(nrows=nrows, ncols=ncols)
    for ax, row in zip(axarr.flat, X, strict=False):
        ax.imshow(row.reshape(side, side, order="F"), cmap="gray")
        ax.axis("off")
    fig.subplots_adjust(hspace=0, wspace=0)
    if title is not None:
        fig.suptitle(title)


mat = np.load("data/kmeans_clustering_pca/faces.npz")
X = mat["X"]  # (5000, 1024)
display_data(X, title="Sample faces")

# --- 2.4.1 PCA on faces ---
X_norm, mu, sigma = normalize_features(X)
U, S = pca(X_norm)
display_data(U.T, nrows=6, ncols=6, title="Top 36 eigenfaces")  # eigenfaces

# --- 2.4.2 Dimensionality reduction ---
variance_kept = np.cumsum(S / S.sum())
plt.figure()
plt.semilogx(variance_kept)
plt.title("Variance kept vs. number of components")
plt.ylabel("Variance kept")
plt.xlabel("Number of Principal Components")
plt.show()

# smallest K keeping 95% of the variance; +1 because the index is zero-based
K = int(np.flatnonzero(variance_kept >= 0.95)[0]) + 1  # expect 130
Z = project_data(X_norm, U, K)
print(Z.shape)  # expect (5000, 130)
X_rec = recover_data(Z, U, K)

faces_fig = plt.figure(figsize=(20, 10))
faces_fig.suptitle("Faces: original vs. PCA reconstruction (K = 130)")
original_fig, recovered_fig = faces_fig.subfigures(1, 2, wspace=0.02)
display_data(X, fig=original_fig, title="Original")
display_data(X_rec * sigma + mu, fig=recovered_fig, title="Recovered")
plt.show()

# --- 2.5 PCA for visualization ---
X_pix_norm, _, _ = normalize_features(X_pix)
U_pix, _ = pca(X_pix_norm)
Z_pix = project_data(X_pix_norm, U_pix, 2)

sample = rng.choice(X_pix.shape[0], size=1000, replace=False)  # keep the plots readable
fig = plt.figure(figsize=(8, 4))
ax3d = fig.add_subplot(121, projection="3d")
ax3d.scatter(*X_pix[sample].T, c=idx_pix[sample], cmap="tab20", s=5)
ax3d.set_title("RGB space")
ax3d.set_xlabel("R")
ax3d.set_ylabel("G")
ax3d.set_zlabel("B")
ax2d = fig.add_subplot(122)
ax2d.scatter(*Z_pix[sample].T, c=idx_pix[sample], cmap="tab20", s=5)
ax2d.set_title("PCA, 2 components")
ax2d.set_xlabel("PC 1")
ax2d.set_ylabel("PC 2")
plt.show()
