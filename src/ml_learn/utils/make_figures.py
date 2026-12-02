"""Generate the figures for the ex1 notes.

Uses data/linear_regression/food_truck_profits.npz and house_prices.npz if they
exist; otherwise falls back to synthetic data of the same shape, and marks the
plots as illustrative.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(0)
P1 = "data/linear_regression/food_truck_profits.npz"
P2 = "data/linear_regression/house_prices.npz"
real1, real2 = Path(P1).exists(), Path(P2).exists()

# ---- data: one variable (population, profit)
if real1:
    d = np.load(P1)
    x, y = d["X"][:, 0], d["y"]
else:
    x = np.clip(5 + rng.gamma(2, 1.8, 97), 5, 22.5)
    y = -3.6 + 1.17 * x + rng.normal(0, 3.0, x.size)
tag1 = "" if real1 else " (synthetic data)"

# ---- data: two variables (size, bedrooms, price)
if real2:
    d = np.load(P2)
    x2, y2 = d["X"], d["y"]
else:
    size = rng.uniform(800, 4500, 47)
    beds = np.clip(np.round(size / 1000 + rng.normal(0, 0.8, 47)), 1, 5)
    x2 = np.column_stack([size, beds])
    y2 = 130 * size + 5000 * beds + rng.normal(0, 40000, 47)
tag2 = "" if real2 else " (synthetic data)"


def loss(X, y, t):
    e = X @ t - y
    return e @ e / (2 * y.size)


def gd(X, y, alpha, n):
    t = np.zeros(X.shape[1])
    hist = np.zeros(n)
    for i in range(n):
        t = t - alpha * X.T @ (X @ t - y) / y.size
        hist[i] = loss(X, y, t)
    return t, hist


X = np.column_stack([np.ones_like(x), x])
theta, hist = gd(X, y, 0.01, 1500)

# Fig 1: scatter
plt.figure(figsize=(6, 4))
plt.plot(x, y, "rx")
plt.xlabel("Population of City in 10,000s")
plt.ylabel("Profit in $10,000s")
plt.title("Training data" + tag1)
plt.tight_layout()
plt.savefig("ex1_fig_scatter.png", dpi=130)
plt.close()

# Fig 2: fit
plt.figure(figsize=(6, 4))
plt.plot(x, y, "rx", label="Training data")
xs = np.array([x.min(), x.max()])
plt.plot(xs, theta[0] + theta[1] * xs, "b-", label="Linear regression")
plt.xlabel("Population of City in 10,000s")
plt.ylabel("Profit in $10,000s")
plt.title("Training data with linear regression fit" + tag1)
plt.legend()
plt.tight_layout()
plt.savefig("ex1_fig_fit.png", dpi=130)
plt.close()

# Fig 3/4: cost surface and contour
t0 = np.linspace(-10, 10, 100)
t1 = np.linspace(-1, 4, 100)
J = np.array([[loss(X, y, np.array([a, b])) for b in t1] for a in t0])
T0, T1 = np.meshgrid(t0, t1)

fig = plt.figure(figsize=(6, 5))
ax = fig.add_subplot(projection="3d")
ax.plot_surface(T0, T1, J.T, cmap="jet", rstride=5, cstride=5)
ax.set_xlabel(r"$\theta_0$")
ax.set_ylabel(r"$\theta_1$")
ax.set_zlabel(r"$J(\theta)$")
ax.set_title("Cost surface" + tag1)
plt.tight_layout()
plt.savefig("ex1_fig_surface.png", dpi=130)
plt.close()

plt.figure(figsize=(6, 4.5))
plt.contour(T0, T1, J.T, levels=np.logspace(-2, 3, 20))
plt.plot(theta[0], theta[1], "rx", markersize=10)
plt.xlabel(r"$\theta_0$")
plt.ylabel(r"$\theta_1$")
plt.title("Cost contours, gradient descent solution (red x)" + tag1, fontsize=9)
plt.tight_layout()
plt.savefig("ex1_fig_contour.png", dpi=130)
plt.close()

# Fig 5: convergence at one learning rate (normalized features, raw y)
mu, sd = x2.mean(0), x2.std(0, ddof=1)
X2 = np.column_stack([np.ones(len(y2)), (x2 - mu) / sd])
_, h = gd(X2, y2, 0.01, 400)
plt.figure(figsize=(6, 4))
plt.plot(h)
plt.xlabel("Iteration number")
plt.ylabel(r"$J(\theta)$")
plt.title("Convergence of gradient descent" + tag2)
plt.tight_layout()
plt.savefig("ex1_fig_convergence.png", dpi=130)
plt.close()

# Fig 6: learning rates
plt.figure(figsize=(6, 4))
for a in [0.3, 0.1, 0.03, 0.01]:
    _, h = gd(X2, y2, a, 50)
    plt.plot(h, label=f"alpha={a}")
plt.xlabel("Number of iterations")
plt.ylabel(r"$J(\theta)$")
plt.title("Effect of the learning rate" + tag2)
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig("ex1_fig_learning_rates.png", dpi=130)
plt.close()

print("real data used:", real1, real2)
