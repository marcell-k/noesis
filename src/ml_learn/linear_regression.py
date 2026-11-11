"""Linear Regression."""

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

# 2 Linear Regression with one Variable

# 2.1 Plotting the data
data = np.loadtxt("data/ex1/data1.txt", delimiter=",")
x, y = data[:, 0], data[:, 1]
# plt.figure()
# plt.plot(x, y, "x", color="r")
# plt.xlabel(r"Population of City in 10,000s")
# plt.ylabel(r"Profit in $10,000s")
# plt.show()


# 2.2 Gradient Descent
type Vector = npt.NDArray[np.float64]
type f64 = np.float64

# Add intercept column -> shape (m, 2)
X = np.column_stack([np.ones_like(x), x])


def compute_loss(X: Vector, y: Vector, theta: Vector) -> f64:
    """J(theta) = 1/(2m) * sum((X @ theta - y)^2)."""
    m = y.shape[0]
    err = X @ theta - y
    return np.float64(err @ err / (2 * m))


def gradient_descent(
    X: Vector, y: Vector, theta: Vector, alpha: f64, num_iters: int
) -> tuple[Vector, Vector]:
    """Gradient descent."""
    m = y.shape[0]
    theta = theta.copy()
    history = np.zeros(num_iters)
    for i in range(num_iters):
        theta -= alpha * (X.T @ (X @ theta - y)) / m
        history[i] = compute_loss(X, y, theta)
    return theta, history


# 2.3 Compute the loss J(0)
print(compute_loss(X, y, np.ones(2)))

# 2.4 Gradient descent
alpha = np.float64(0.01)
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

# Visualizing J(theta)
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

# 3 Linear Regression with multiple variables
data = np.loadtxt("data/ex1/data2.txt", delimiter=",")
x, y = data[:, :-1], data[:, -1]

# fig, ax = plt.subplots(1, 2, figsize=(8, 4))
# ax[0].plot(x[:, 0], y, "x", color="r")
# ax[0].set_xlabel("Size of house [sq ft]")
# ax[0].set_ylabel("Price of house")
# ax[1].plot(x[:, 1], y, "x", color="r")
# ax[1].set_xlabel("Number of bedrooms")
# ax[1].set_ylabel("Price of house")
# plt.tight_layout()
# plt.show()


# 3.1 Feature Normalization
def normalize(x: Vector) -> tuple[Vector, Vector, Vector]:
    """Normalize features using standard scaler."""
    mean = np.mean(x, 0)
    std = np.std(x, 0)
    return (x - mean) / std, mean, std


# 3.2 Gradient Descent
X, mean, std = normalize(x)
X = np.hstack((np.ones((X.shape[0], 1)), X))

alpha = np.float64(0.01)
iterations = 400
theta = np.zeros(3)
theta, history = gradient_descent(X, y, theta, alpha, iterations)

# plt.figure()
# plt.plot(history)
# plt.xlabel("Iteration number")
# plt.ylabel(r"$J(\theta)$")
# plt.show()

# Estimate the price of a 1650 sq-ft, 3 br house
vals = (np.array([1650, 3]) - mean) / std
vals = np.hstack((np.array([1]), vals))
predict = np.dot(theta, vals)
print(f"A 1650 sq-ft, 3 bedrroom house will cost `{predict:.2f}`$.")

# plot the data and prediction
# fig, ax = plt.subplots(1, 2, figsize=(8, 4))
# ax[0].plot(x[:, 0], y, "x", color="r")
# ax[0].plot(1650, predict, "x", color="b", mew=2)
# ax[0].set_xlabel(r"Size of house [sq ft]")
# ax[0].set_ylabel(r"Price of house")
# ax[1].plot(x[:, 1], y, "x", color="r")
# ax[1].plot(3, predict, "x", color="b", mew=2)
# ax[1].set_xlabel(r"Number of bedrooms")
# ax[1].set_ylabel(r"Price of house")
# plt.tight_layout()
# plt.show()

# 3.2.1 Selecting learning rates
alphas = [0.9, 0.3, 0.1, 0.03, 0.01]
for alpha in alphas:
    _theta, history = gradient_descent(X, y, theta, np.float64(alpha), 50)
    plt.plot(history, label=f"learning rate={alpha}")
# plt.ylabel(r"$J(\theta)$")
# plt.xlabel("Number of iterations")
# plt.legend(loc="best", frameon=False)
# plt.show()


# 3.2 Normal Equations
def normal_eq(x: Vector, y: Vector) -> Vector:
    """Closed-form least squares: theta = (X^T X)^-1 X^T y."""
    inv_term = np.linalg.inv(np.dot(x.T, x))
    return np.dot(inv_term, np.dot(x.T, y))


# re-compute X with out normalization
X = np.hstack((np.ones((x.shape[0], 1)), x))

# get solution with normal equation
theta_norm = normal_eq(X, y)
# Estimate the price of a 1650 sq-ft, 3 br house
vals = np.array([1650, 3])
vals = np.hstack((np.array([1]), vals))
predict = np.dot(theta_norm, vals)
print(f"A 1650 sq-ft, 3 bedrroom house will cost `{predict:.2f}`$.")
