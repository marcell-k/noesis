"""K-Means clustering and Principal Component Analysis (PCA)."""

import imread
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as si
from numpy.typing import NDArray

type Vector = NDArray[np.float64]
random = np.random.default_rng(89)

plt.rcParams["axes.formatter.limits"] = [-3, 3]
plt.rcParams["font.size"] = 12
plt.rcParams["axes.labelsize"] = 12


# --- 1. K-means Clustering ---
# --- 1.1 Implementing K-means ---
def find_closest_centroids(X: Vector, centroids: list[Vector]):
    K = len(centroids)

    norm = np.zeros((X.shape[0], K))
    for j in range(K):
        norm[:, j] = np.sum(np.abs(X - centroids[j]), axis=1) ** 2

    return np.argmin(norm, axis=1)


def compute_centroids(X, idx, K):
    m, n = X.shape

    centroids = np.zeros((K, n))
    for j in range(K):
        ind = j == idx
        centroids[j, :] = np.mean(X[ind, :], axis=0)

    return centroids


a = si.loadmat("data/ex7/ex7data2.mat")
X = a["X"]
plt.plot(X[:, 0], X[:, 1], ".")

plt.show()

# --- 1.1.1 Finded closest centroids ---
K = 3
initial_centroids = [np.array([3, 3]), np.array([6, 2]), np.array([8, 5])]

idx = find_closest_centroids(X, initial_centroids)
print(idx[:3])
for ii in range(K):
    ind = idx == ii
    plt.plot(X[ind[:], 0], X[ind[:], 1], ".")
    plt.plot(initial_centroids[ii][0], initial_centroids[ii][1], "xk", mew=2)

plt.show()
# --- 1.1.2 Computing the centroid means ---
centroids = compute_centroids(X, idx, K)
print(centroids)


# --- 1.2 K-means on example data set ---
def run_kmeans(X, initial_centroids, max_iters: int, plot_progress: bool = True):
    # initial values
    m, _ = X.shape
    K = len(initial_centroids)
    centroids = list(initial_centroids)
    all_centroids = []
    idx = np.zeros(m)

    for _ in range(max_iters):
        idx = find_closest_centroids(X, centroids)
        centroids = compute_centroids(X, idx, K)
        all_centroids.append(centroids)

    if plot_progress:
        for j in range(K):
            x = [ac[j, 0] for ac in all_centroids]
            y = [ac[j, 1] for ac in all_centroids]
            plt.plot(x, y, "x-", color="k", mew=2)

        for i in range(K):
            ind = idx == i
            plt.plot(X[ind[:], 0], X[ind[:], 1], ".")

    return centroids, idx


K = 3
max_iters = 10
initial_centroids = [np.array([3, 3]), np.array([6, 2]), np.array([8, 5])]

centroids, idx = run_kmeans(X, initial_centroids, max_iters)


# --- 1.3 Random Initialization ---
def kMeans_init_centroids(X: Vector, K: int):
    ind = random.permutation(X.shape[0])

    return X[ind[:K], :]


# K = 3
# max_iters = 20
#
# for _ in range(10):
#     plt.figure()
#     initial_centroids = kMeans_init_centroids(X, K)
#     centroids, idx = run_kmeans(X, initial_centroids, max_iters)

# --- 1.4 Image compression with K-means ---
a = si.loadmat("data/ex7/bird_small.mat")
A = a["A"] / 255
X = np.reshape(A, (A.shape[0] * A.shape[1], 3))
plt.imshow(A, extent=(0, 1, 0, 1))
plt.show()

K = 20
max_iters = 100

initial_centroids = kMeans_init_centroids(X, K)

centroids, idx = run_kmeans(X, initial_centroids, max_iters, plot_progress=False)
# find closest members
idx = find_closest_centroids(X, centroids)

# map each pixex to its centroid value
X_recovered = centroids[idx, :]

# reshape
X_recovered = np.reshape(X_recovered, (A.shape[0], A.shape[1], 3))
fig = plt.figure(figsize=(8, 4))

ax1 = fig.add_subplot(121)
ax1.imshow(A, extent=(0, 1, 0, 1))
ax1.set_title("Original")

ax2 = fig.add_subplot(122)
ax2.imshow(X_recovered, extent=(0, 1, 0, 1))
ax2.set_title("Recovered")
plt.show()


# --- 2 Principal Component Analysis ---
# --- 2.1 Example Dataset ---
a = si.loadmat("data/ex7/ex7data1.mat")
X = a["X"]
plt.figure()
plt.plot(X[:, 0], X[:, 1], "bo")
plt.show()


# --- 2.2 Implementing PCA ---
def normalize_features(X: Vector):
    # compute mean and standard deviation
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)

    X_norm = (X - mu) / sigma

    return X_norm, mu, sigma


def pca(X: Vector):
    m, _ = X.shape

    # compute covariance matrix
    Sigma = np.dot(X.T, X) / m

    # SVD
    u, s, v = np.linalg.svd(Sigma)

    return u, s


def draw_line(p1, p2, *args, **kwargs):

    plt.plot([p1[0], p2[0]], [p1[1], p2[1]], *args, **kwargs)


# feature normalize
X_norm, mu, sigma = normalize_features(X)

# perform PCA
U, S = pca(X_norm)
plt.figure(figsize=(5, 5))
plt.plot(X[:, 0], X[:, 1], "bo")
draw_line(mu, mu + 1.5 * S[0] * U[:, 0], lw=2, color="k")
draw_line(mu, mu + 1.5 * S[1] * U[:, 1], lw=2, color="k")
plt.xlim(0.5, 7)
plt.show()

# print(U[0, 0], U[1, 0])  # -0.707106781187 - 0.707106781187
# print(X.shape)  # (50, 2)


# --- 2.3 Dimensionality Reduction with PCA ---
def project_data(X, U, K):
    return np.dot(X, U[:, :K])


def recover_data(Z, U, K):
    return np.dot(Z, U[:, :K].T)


# --- 2.3.1 Projecting the data onto principal components ---
K = 1
Z = project_data(X_norm, U, 1)
# print(Z.shape, Z[0])  #  (50, 1) [ 1.49631261]

# --- 2.3.2 Reconstructing an approximation of the data ---
X_rec = recover_data(Z, U, K)
# print(X_rec[0, 0], X_rec[0, 1])  #  -1.05805279222 -1.05805279222

# --- 2.3.3 Visualizing projections ---
plt.figure(figsize=(5, 5))
plt.plot(X_norm[:, 0], X_norm[:, 1], "bo")
plt.plot(X_rec[:, 0], X_rec[:, 1], "ro")
for ii in range(X_norm.shape[0]):
    draw_line(X_norm[ii, :], X_rec[ii, :], "--k")
plt.xlim(-4, 3)
plt.ylim(-4, 3)
plt.show()

# --- 2.4 Face Image Dataset ---
a = si.loadmat("data/ex7/ex7faces.mat")
X = a["X"]


def display_data(X: Vector, nrows: int = 10, ncols: int = 10):
    # set up array
    fig, axarr = plt.subplots(nrows=nrows, ncols=ncols, figsize=(nrows, ncols))

    nblock = int(np.sqrt(X.shape[1]))

    # loop over randomly drawn numbers
    ct = 0
    for ii in range(nrows):
        for jj in range(ncols):
            # ind = np.random.randint(X.shape[0])
            tmp = X[ct, :].reshape(nblock, nblock, order="F")
            axarr[ii, jj].imshow(tmp, cmap="gray")
            plt.setp(axarr[ii, jj].get_xticklabels(), visible=False)
            plt.setp(axarr[ii, jj].get_yticklabels(), visible=False)
            plt.minorticks_off()
            ct += 1

    fig.subplots_adjust(hspace=0, wspace=0)


display_data(X)

# --- 2.4.1 PCA on faces ---
# feature normalization
X_norm, mu, sigma = normalize_features(X)

# run PCA
U, S = pca(X_norm)
display_data(U.T, nrows=6, ncols=6)

# --- 2.4.2 Dimensionality reduction ---
# get cumulative sum of principal components (i.e. fidelity)
plt.figure()
plt.semilogx(np.cumsum(S / S.sum()))
plt.ylabel("Fidelity")
plt.xlabel("Number of Principal Components")
plt.show()

# find number of cumulative components such that fidelity is 95%
K = np.flatnonzero(np.cumsum(S / S.sum()) > 0.95)[0]
Z = project_data(X_norm, U, K)
print(Z.shape)  #  (5000, 129)
X_rec = recover_data(Z, U, K)
display_data(X_norm * sigma + mu)
plt.suptitle("Original")

display_data(X_rec * sigma + mu)
plt.suptitle("Recovered")
