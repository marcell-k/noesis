# K-Means Clustering and PCA: Math and Plots

## Symbols

| Symbol | Meaning |
|---|---|
| `m`, `n` | examples, features |
| `K` | number of clusters, or retained components |
| `x⁽ⁱ⁾` | i-th example, `x⁽ⁱ⁾ ∈ ℝⁿ` |
| `μ_k` | centroid `k` |
| `c⁽ⁱ⁾`, `idx⁽ⁱ⁾` | centroid assigned to example `i` (`0…K−1` Python, `1…K` Octave) |
| `J` | distortion, the K-means cost |
| `Σ` | covariance matrix, `n × n` |
| `U`, `S` | SVD of `Σ`; columns of `U` are principal components, `S` their variances |
| `z⁽ⁱ⁾`, `x_approx` | projection of `x⁽ⁱ⁾`; reconstruction from `z` |

## 1. K-means clustering

Unsupervised: no labels. Group examples into `K` clusters by alternating two steps until centroids stop moving.

### 1.1 Assignment step

Each example goes to the closest centroid (squared Euclidean distance):

![Closest centroid](../../data/kmeans_clustering_pca/images/math/eq_closest_centroid.png)

Toy data: 300 points, `K = 3`, initial centroids `(3, 3)`, `(6, 2)`, `(8, 5)`.

![Closest centroids after initialization](../../data/kmeans_clustering_pca/images/ex7_fig_kmeans_assignments.png)

### 1.2 Update step

Each centroid moves to the mean of its points:

![Centroid mean](../../data/kmeans_clustering_pca/images/math/eq_centroid_mean.png)

An empty cluster has no mean: `compute_centroids` keeps its previous centroid.

### 1.3 Running K-means

Alternate both steps. Always converges, possibly to a local optimum. Ten iterations on the toy set:

![K-means progress, iteration 10](../../data/kmeans_clustering_pca/images/ex7_fig_kmeans_progress.png)

### 1.4 Random initialization

Pick `K` distinct examples (permute the row indices, take the first `K`). Score a run with the distortion:

![Distortion](../../data/kmeans_clustering_pca/images/math/eq_distortion.png)

Run from several random starts, keep the lowest `J`. A bad start can trap a run in a poor local optimum.

### 1.5 Image compression

Each pixel is a point in RGB space: `128 × 128` image becomes `16,384 × 3`. Cluster into `K = 16` colors, replace each pixel by its centroid color.

![Original 128 x 128 image](../../data/kmeans_clustering_pca/images/ex7_fig_bird_original.png)

![Original image size](../../data/kmeans_clustering_pca/images/math/eq_bits_original.png)

![Compressed image size](../../data/kmeans_clustering_pca/images/math/eq_bits_compressed.png)

![Compression factor](../../data/kmeans_clustering_pca/images/math/eq_compression_factor.png)

Dictionary: 16 colors × 24 bits. Each pixel needs 4 bits (`2⁴ = 16`).

![Original and reconstructed image](../../data/kmeans_clustering_pca/images/ex7_fig_bird_reconstructed.png)

Most of the picture stays; smooth gradients turn into flat patches.

## 2. Principal component analysis

PCA finds directions of largest variance and projects data onto them.

### 2.1 Example dataset

50 points in 2-D, one large-variance direction, one small.

![Example Dataset 1](../../data/kmeans_clustering_pca/images/ex7_fig_pca_data.png)

### 2.2 Normalize, covariance, SVD

Normalize first (subtract mean, divide by std), else large-unit features dominate. Covariance, examples in rows:

![Covariance matrix](../../data/kmeans_clustering_pca/images/math/eq_covariance.png)

Then SVD:

![SVD](../../data/kmeans_clustering_pca/images/math/eq_svd.png)

Top component for the example: about `[-0.707, -0.707]`. Sign is arbitrary: `U₁` and `-U₁` both valid.

![Computed eigenvectors](../../data/kmeans_clustering_pca/images/ex7_fig_pca_eigenvectors.png)

### 2.3 Projection and recovery

Keep first `K` columns of `U`:

![Projection onto principal components](../../data/kmeans_clustering_pca/images/math/eq_projection.png)

Map back:

![Recovery from the projection](../../data/kmeans_clustering_pca/images/math/eq_recovery.png)

![Normalized and projected data](../../data/kmeans_clustering_pca/images/ex7_fig_pca_projection.png)

Blue: normalized data. Red: projections. Only information along `U₁` survives.

### 2.4 Face images

5000 grayscale faces, `32 × 32` = 1024 pixels per row.

![Faces dataset](../../data/kmeans_clustering_pca/images/ex7_fig_faces.png)

Each row of `Uᵀ` reshaped to `32 × 32` is an eigenface. Top 36:

![Top 36 principal components](../../data/kmeans_clustering_pca/images/ex7_fig_face_components.png)

Reduce 1024 → 100 dimensions:

![Face dimensions](../../data/kmeans_clustering_pca/images/math/eq_face_dimensions.png)

![Original and reconstructed faces](../../data/kmeans_clustering_pca/images/ex7_fig_face_reconstruction.png)

General structure stays, fine detail goes. Variance kept by `K` components:

![Variance kept](../../data/kmeans_clustering_pca/images/math/eq_variance_kept.png)

### 2.5 PCA for visualization

Pixel clusters in 3-D RGB space, then PCA to 2 components (a rotation to the view with most spread):

![Pixel colors in RGB space](../../data/kmeans_clustering_pca/images/ex7_fig_pixels_3d.png)

![2-D visualization produced by PCA](../../data/kmeans_clustering_pca/images/ex7_fig_pixels_2d.png)

## Reference values

| Quantity | Value |
|---|---|
| first three assignments | `[1 3 2]` Octave / `[0 2 1]` Python |
| centroids after one update | (2.428, 3.158), (5.814, 2.634), (7.119, 3.617) |
| centroids after 10 iterations | (1.954, 5.026), (3.044, 1.015), (6.034, 3.001) |
| image size, original / compressed | 393,216 / 65,920 bits (factor about 6) |
| top principal component | [-0.707, -0.707] |
| first projected value | 1.481 Octave / 1.496 Python |
| first recovered example | [-1.047, -1.047] Octave / [-1.058, -1.058] Python |
| faces, `K = 100` | 5000 × 100, 93.2% variance |
| components for 95% variance | 130 |

## Implementation notes

`kmeans_clustering_pca.py` functions: `find_closest_centroids`, `compute_centroids`, `distortion`, `run_kmeans`, `kmeans_init_centroids`, `normalize_features`, `pca`, `project_data`, `recover_data`, `display_data`.

`normalize_features` uses `ddof = 0`; Octave `std` uses `ddof = 1`. Hence small differences in projected and recovered values.
