# K-Means Clustering and PCA: Math and Plots

## Symbols

| Symbol | Meaning |
|---|---|
| `m`, `n` | examples (300 toy 2-D points; 16,384 pixels; 5000 faces), features (2; 3 RGB; 1024) |
| `K` | number of clusters, or number of retained components |
| `x⁽ⁱ⁾` | i-th example, `x⁽ⁱ⁾ ∈ ℝⁿ` |
| `μ_j`, `μ_k` | position of centroid `j` / `k` |
| `c⁽ⁱ⁾`, `idx⁽ⁱ⁾` | centroid assigned to example `i` (`0…K−1` in Python, `1…K` in Octave) |
| `C_k` | set of examples assigned to centroid `k` |
| `J` | distortion, the K-means cost |
| `Σ` | covariance matrix, `n × n` |
| `U`, `S`, `V` | SVD factors of `Σ`; columns of `U` are principal components |
| `U_reduce` | first `K` columns of `U` |
| `z⁽ⁱ⁾` | low-dimensional projection of `x⁽ⁱ⁾` |
| `x_approx` | reconstruction of `x` from `z` |

## 1. K-means clustering

Unsupervised: no labels. Group `m` examples into `K` cohesive clusters by alternating two steps until the centroids stop moving.

### 1.1 Assignment step

Every example goes to the closest centroid:

![Closest centroid](../../data/ex7/images/math/eq_closest_centroid.png)

`c⁽ⁱ⁾` is the index of the winning centroid, `idx⁽ⁱ⁾` in the starter code.

Toy data: 300 points, `K = 3`, initial centroids `(3, 3)`, `(6, 2)`, `(8, 5)`.

![Closest centroids after initialization](../../data/ex7/images/ex7_fig_kmeans_assignments.png)

The first three assignments are `[1 3 2]` in Octave, `[0 2 1]` in Python.

### 1.2 Update step

Each centroid moves to the mean of the points assigned to it:

![Centroid mean](../../data/ex7/images/math/eq_centroid_mean.png)

If examples `x⁽³⁾` and `x⁽⁵⁾` belong to centroid `k = 2`, then `μ₂ = (x⁽³⁾ + x⁽⁵⁾) / 2`.

After the first update:

| `k` | `μ_k` |
|---|---|
| 1 | (2.428, 3.158) |
| 2 | (5.814, 2.634) |
| 3 | (7.119, 3.617) |

**Note.** An empty cluster has no mean. Keep its previous centroid, or reseed it from a random example.

### 1.3 Running K-means

Alternate assignment and update. The algorithm always converges, but possibly to a local optimum. Ten iterations on the toy set:

![K-means progress, iteration 10](../../data/ex7/images/ex7_fig_kmeans_progress.png)

Final centroids:

| `k` | `μ_k` |
|---|---|
| 1 | (1.954, 5.026) |
| 2 | (3.044, 1.015) |
| 3 | (6.034, 3.001) |

### 1.4 Random initialization

Pick `K` distinct examples: permute the row indices, take the first `K`. Never pick the same example twice.

To compare runs, score each with the distortion:

![Distortion](../../data/ex7/images/math/eq_distortion.png)

Run K-means several times from different random starts and keep the solution with the lowest `J`. A bad start can trap the algorithm in a poor local optimum.

### 1.5 Image compression with K-means

Treat every pixel as a point in 3-D RGB space. A `128 × 128` image becomes a `16,384 × 3` matrix; cluster it into `K = 16` colors and replace each pixel by its centroid color.

![Original 128 x 128 image](../../data/ex7/images/ex7_fig_bird_original.png)

Storage before and after:

![Original image size](../../data/ex7/images/math/eq_bits_original.png)

![Compressed image size](../../data/ex7/images/math/eq_bits_compressed.png)

![Compression factor](../../data/ex7/images/math/eq_compression_factor.png)

The dictionary holds 16 colors at 24 bits each; each pixel then needs only 4 bits, since `2⁴ = 16`.

![Original and reconstructed image](../../data/ex7/images/ex7_fig_bird_reconstructed.png)

The reconstruction keeps most of the picture but shows compression artifacts: smooth gradients turn into flat patches.

## 2. Principal component analysis

PCA finds the directions of largest variance and projects data onto them, reducing dimension while keeping as much information as possible.

### 2.1 Example dataset

50 points in 2-D, one direction of large variance and one of small variance.

![Example Dataset 1](../../data/ex7/images/ex7_fig_pca_data.png)

### 2.2 Normalize, covariance, SVD

Normalize first: subtract each feature's mean, divide by its standard deviation. Otherwise a feature measured in larger units would dominate.

Covariance matrix, with examples in rows:

![Covariance matrix](../../data/ex7/images/math/eq_covariance.png)

`Σ` is `n × n`, not the summation operator. Then run SVD:

![SVD](../../data/ex7/images/math/eq_svd.png)

Columns of `U` are the principal components, `S` holds the singular values (variance along each component).

Top component for the example dataset: about `[-0.707, -0.707]`. The sign is arbitrary: `U₁` and `-U₁` are equally valid.

![Computed eigenvectors](../../data/ex7/images/ex7_fig_pca_eigenvectors.png)

### 2.3 Projection and recovery

Keep the first `K` columns of `U` and project:

![Projection onto principal components](../../data/ex7/images/math/eq_projection.png)

Projecting the `50 × 2` dataset with `K = 1` gives a `50 × 1` vector.

Recover an approximation by mapping back:

![Recovery from the projection](../../data/ex7/images/math/eq_recovery.png)

First example: `z ≈ 1.481`, `x_approx ≈ [-1.047, -1.047]` in Octave. With Python's `ddof = 0` the values are `1.496` and `[-1.058, -1.058]`.

![Normalized and projected data](../../data/ex7/images/ex7_fig_pca_projection.png)

Blue circles are the normalized data, red circles the projections. Only the information along `U₁` survives.

### 2.4 Face image dataset

5000 grayscale faces, each `32 × 32`, so every row of `X` has 1024 pixels.

![Faces dataset](../../data/ex7/images/ex7_fig_faces.png)

PCA on the normalized faces gives eigenfaces: each row of `Uᵀ` reshaped to `32 × 32`. The first 36 capture the largest variations:

![Top 36 principal components](../../data/ex7/images/ex7_fig_face_components.png)

Reduce each face from 1024 to 100 dimensions:

![Face dimensions](../../data/ex7/images/math/eq_face_dimensions.png)

Recovering from only 100 components keeps the general structure and loses fine detail:

![Original and reconstructed faces](../../data/ex7/images/ex7_fig_face_reconstruction.png)

That is more than a 10× smaller input for a downstream classifier, with little loss for recognition.

Variance kept by `K` components:

![Variance kept](../../data/ex7/images/math/eq_variance_kept.png)

100 components keep about **93.2%**; reaching 95% needs 130.

### 2.5 PCA for visualization

The K-means pixel clusters live in 3-D RGB space:

![Pixel colors in RGB space](../../data/ex7/images/ex7_fig_pixels_3d.png)

PCA to two components gives a flat view:

![2-D visualization produced by PCA](../../data/ex7/images/ex7_fig_pixels_2d.png)

PCA can be read as a rotation that picks the view with maximum spread, usually the most informative 2-D picture.

## Reference values

| Quantity | Value |
|---|---|
| first three assignments | `[1 3 2]` Octave / `[0 2 1]` Python |
| centroids after one update | (2.428, 3.158), (5.814, 2.634), (7.119, 3.617) |
| centroids after 10 iterations | (1.954, 5.026), (3.044, 1.015), (6.034, 3.001) |
| top principal component | [-0.707, -0.707] |
| first projected value | 1.481 Octave / 1.496 Python |
| first recovered example | [-1.047, -1.047] Octave / [-1.058, -1.058] Python |
| original image size | 393,216 bits |
| compressed image size | 65,920 bits |
| compression factor | about 6 |
| face matrix | 5000 × 1024 |
| faces with `K = 100` | 5000 × 100, 93.2% variance |
| components for 95% variance | 130 |

## Implementation notes

Reference `.m` files map to `kmeans_clustering_pca.py`:

- `find_closest_centroids`: squared distance to every centroid, `argmin`.
- `compute_centroids`: mean of the assigned points.
- `kmeans_init_centroids`: random permutation, first `K` rows.
- `run_kmeans`: alternate assignment and update.
- `normalize_features`, `pca`: mean/std scaling, `Σ = XᵀX / m`, `np.linalg.svd`.
- `project_data`, `recover_data`: `X @ U[:, :K]` and `Z @ U[:, :K].T`.
- `display_data`: 32 × 32 faces reshaped column-major.

`normalize_features` uses `ddof = 0`; Octave `std` uses `ddof = 1`. That is why the projected and recovered values differ slightly from the exercise output.

The reference `.py` compresses the bird with `K = 20`; the exercise text uses `K = 16`.
