"""Linear regression with one and multiple variables."""

import numpy as np
import numpy.typing as npt

type Vector = npt.NDArray[np.float64]
type Matrix = npt.NDArray[np.float64]

# --- 2. Linear regression with one variable ---

# --- 2.1 Plotting the data ---
data = np.load("data/linear_regression/food_truck_profits.npz")
x, y = data["X"][:, 0], data["y"]  # city population (10,000s), profit ($10,000s)
# plt.figure()
# plt.plot(x, y, "x", color="r")
# plt.xlabel(r"Population of City in 10,000s")
# plt.ylabel(r"Profit in $10,000s")
# plt.show()

# Add intercept column -> shape (m, 2)
X = np.column_stack([np.ones_like(x), x])


# --- 2.2 Gradient descent ---
def compute_loss(X: Matrix, y: Vector, theta: Vector) -> float:
    """Squared-error cost J(theta) = 1/(2m) * sum((X @ theta - y)^2)."""
    m = y.shape[0]
    err = X @ theta - y
    return float(err @ err / (2 * m))


def gradient_descent(
    X: Matrix, y: Vector, theta: Vector, alpha: float, num_iters: int
) -> tuple[Vector, Vector]:
    """Batch gradient descent; return final theta and the cost after every step."""
    m = y.shape[0]
    theta = theta.copy()
    history = np.zeros(num_iters)
    for i in range(num_iters):
        theta -= alpha * (X.T @ (X @ theta - y)) / m
        history[i] = compute_loss(X, y, theta)
    return theta, history


# --- 2.3 Compute the loss J(theta) ---
print(f"Cost at theta = [0, 0]: {compute_loss(X, y, np.zeros(2)):.2f}")  # about 32.07

# --- 2.4 Gradient descent ---
alpha = 0.01
iterations = 1500

theta, history = gradient_descent(X, y, np.zeros(2), alpha, iterations)
print(f"{theta=}")

# Loss curve + fit
# plt.figure()
# plt.plot(history)
# plt.xlabel("Iteration")
# plt.ylabel("J(theta)")
# plt.show()
#
# plt.figure()
# plt.plot(x, y, "x", color="red")
# plt.plot(x, X @ theta, "-")
# plt.show()

# --- 2.5 Visualizing J(theta) ---
theta0_vals = np.linspace(-10, 10, 100)  # intercept
theta1_vals = np.linspace(-1, 4, 100)  # slope

J_vals = np.zeros((theta0_vals.size, theta1_vals.size))
for i, t0 in enumerate(theta0_vals):
    for j, t1 in enumerate(theta1_vals):
        J_vals[i, j] = compute_loss(X, y, np.array([t0, t1]))

T0, T1 = np.meshgrid(theta0_vals, theta1_vals)

# # Surface plot
# fig = plt.figure()
# ax = fig.add_subplot(projection="3d")
# ax.plot_surface(T0, T1, J_vals.T, cmap="jet", rstride=5, cstride=5, antialiased=True)
# ax.set_xlabel(r"$\theta_0$")
# ax.set_ylabel(r"$\theta_1$")
# ax.set_zlabel(r"$J(\theta)$")

# # Contour plot with the gradient descent solution
# plt.figure()
# plt.contour(T0, T1, J_vals.T, levels=np.logspace(-2, 3, 20))
# plt.plot(theta[0], theta[1], "rx", markersize=10)
# plt.xlabel(r"$\theta_0$")
# plt.ylabel(r"$\theta_1$")
# plt.show()

# --- 3. Linear regression with multiple variables ---
data = np.load("data/linear_regression/house_prices.npz")
x, y = data["X"], data["y"]  # (size, bedrooms), price

# fig, ax = plt.subplots(1, 2, figsize=(8, 4))
# ax[0].plot(x[:, 0], y, "x", color="r")
# ax[0].set_xlabel("Size of house [sq ft]")
# ax[0].set_ylabel("Price of house")
# ax[1].plot(x[:, 1], y, "x", color="r")
# ax[1].set_xlabel("Number of bedrooms")
# ax[1].set_ylabel("Price of house")
# plt.tight_layout()
# plt.show()


# --- 3.1 Feature normalization ---
def normalize(x: Matrix) -> tuple[Matrix, Vector, Vector]:
    """Scale each column to zero mean, unit std (ddof=1); return scaled, mean, std."""
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0, ddof=1)
    return (x - mean) / std, mean, std


# --- 3.2 Gradient descent ---
X, mean, std = normalize(x)
X = np.hstack((np.ones((X.shape[0], 1)), X))

alpha = 0.01
iterations = 400
theta, history = gradient_descent(X, y, np.zeros(3), alpha, iterations)

# plt.figure()
# plt.plot(history)
# plt.xlabel("Iteration number")
# plt.ylabel(r"$J(\theta)$")
# plt.show()

# Estimate the price of a 1650 sq-ft, 3 br house
vals = (np.array([1650, 3]) - mean) / std
vals = np.hstack((np.array([1]), vals))
price = float(np.dot(theta, vals))
print(f"A 1650 sq-ft, 3 bedroom house will cost `{price:.2f}`$.")

# plot the data and prediction
# fig, ax = plt.subplots(1, 2, figsize=(8, 4))
# ax[0].plot(x[:, 0], y, "x", color="r")
# ax[0].plot(1650, price, "x", color="b", mew=2)
# ax[0].set_xlabel(r"Size of house [sq ft]")
# ax[0].set_ylabel(r"Price of house")
# ax[1].plot(x[:, 1], y, "x", color="r")
# ax[1].plot(3, price, "x", color="b", mew=2)
# ax[1].set_xlabel(r"Number of bedrooms")
# ax[1].set_ylabel(r"Price of house")
# plt.tight_layout()
# plt.show()

# --- 3.2.1 Selecting learning rates ---
# every rate starts from zeros, so the curves show the real convergence speed
alphas = [0.9, 0.3, 0.1, 0.03, 0.01]
# for a in alphas:
#     _theta, history = gradient_descent(X, y, np.zeros(3), a, 50)
#     plt.plot(history, label=f"learning rate={a}")
# plt.ylabel(r"$J(\theta)$")
# plt.xlabel("Number of iterations")
# plt.legend(loc="best", frameon=False)
# plt.show()


# --- 3.3 Normal equations ---
def normal_eq(x: Matrix, y: Vector) -> Vector:
    """Closed-form least squares, theta = (X^T X)^-1 X^T y; x needs the ones column."""
    return np.linalg.solve(x.T @ x, x.T @ y)


# re-compute X without normalization
X = np.hstack((np.ones((x.shape[0], 1)), x))

theta_norm = normal_eq(X, y)
# Estimate the price of a 1650 sq-ft, 3 br house
price = float(np.dot(theta_norm, np.array([1, 1650, 3])))
print(f"A 1650 sq-ft, 3 bedroom house will cost `{price:.2f}`$.")  # about 293081
