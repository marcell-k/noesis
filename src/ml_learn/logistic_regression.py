"""Exercise 2: logistic regression and regularized logistic regression."""

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from scipy.optimize import fmin_bfgs

type Vector = npt.NDArray[np.float64]
type f64 = np.float64

# --- 1. Logistic regression ---

# --- 1.1 Visualizing the data ---
data = np.loadtxt("data/ex2/data1.txt", delimiter=",")
x, y = data[:, :2], data[:, 2]  # exam scores, admitted (1) or not (0)


def plot_data(x: Vector, y: Vector) -> None:
    """Scatter plot of the exam data, one marker per class.

    Args:
        x: (m, 2) exam 1 and exam 2 scores.
        y: (m,) labels, 1 = accepted, 0 = not accepted.
    """
    pos = y == 1
    neg = y == 0

    plt.plot(x[pos, 0], x[pos, 1], "+", color="k", ms=7, mew=2, label="Accepted")
    plt.plot(x[neg, 0], x[neg, 1], "o", color="y", ms=7, mew=2, label="Not accepted")
    plt.xlabel("Exam 1 score")
    plt.ylabel("Exam 2 score")
    plt.legend(loc="best")


# plot_data(x, y)


# --- 1.2.1 Sigmoid function ---
def sigmoid(z: Vector) -> Vector:
    """Sigmoid g(z) = 1 / (1 + e^-z), applied element-wise."""
    return 1 / (1 + np.exp(-z))


# xx = np.linspace(-10, 10, 1000)
# plt.figure()
# plt.plot(xx, sigmoid(xx))
# plt.xlabel(r"$x$")
# plt.ylabel(r"$g(x)$")
# plt.show()


# --- 1.2.2 Cost function and gradient ---
def compute_cost(theta: Vector, x: Vector, y: Vector) -> Vector:
    """Logistic regression cost J(theta) (average log loss).

    Args:
        theta: (n+1,) parameters.
        x: (m, n+1) design matrix, first column all ones.
        y: (m,) labels, 0 or 1.

    Returns:
        The scalar cost. A small eps inside log(1 - h) avoids log(0).
    """
    m = y.shape[0]
    eps = 1e-15  # NOTE: tolerance for sigmoid function, fixes loss precision error
    htheta = sigmoid(np.dot(x, theta))

    term1 = np.dot(np.log(htheta + eps), y)
    term2 = np.dot(np.log(1 - htheta + eps), (1 - y))
    return -1 / m * (term1 + term2)


def compute_grad(theta: Vector, x: Vector, y: Vector) -> Vector:
    """Gradient of the logistic regression cost with respect to theta.

    Args:
        theta: (n+1,) parameters.
        x: (m, n+1) design matrix, first column all ones.
        y: (m,) labels, 0 or 1.

    Returns:
        (n+1,) vector of partial derivatives dJ/dtheta_j.
    """
    m = len(y)
    htheta = sigmoid(np.dot(x, theta))
    return np.dot(x.T, (htheta - y)) / m


m, n = x.shape  # (rows, features)
X = np.hstack((np.ones((m, 1)), x))  # prepend intercept column
initial_theta = np.zeros(n + 1)
J = compute_cost(initial_theta, X, y)
grad = compute_grad(initial_theta, X, y)
print(f"Cost at initial theta (zeros): {J}")
print(f"Gradient at initial theta (zeros):\n{grad}")

# --- 1.2.3 Learning parameters with scipy.optimize (BFGS) ---
theta = fmin_bfgs(
    compute_cost, initial_theta, fprime=compute_grad, maxiter=400, args=(X, y), disp=False
)
print(f"Best fit theta: {theta}")
print(f"Cost function at best fit theta: {compute_cost(theta, X, y):.2f}")


def plot_decision_boundary(theta: Vector, x: Vector, y: Vector) -> None:
    """Plot the exam data and the linear decision boundary.

    The boundary is the line theta_0 + theta_1 * x1 + theta_2 * x2 = 0.

    Args:
        theta: (3,) fitted parameters.
        x: (m, 3) design matrix, first column all ones.
        y: (m,) labels, 0 or 1.
    """
    plot_data(x[:, 1:], y)

    xx = np.array([np.min(x[:, 1]), np.max(x[:, 1])])
    yy = (-theta[0] - theta[1] * xx) / theta[2]
    plt.plot(xx, yy, color="b", lw=1.5, label="Decision boundary")
    plt.tight_layout()
    plt.legend()
    plt.show()


# plot_decision_boundary(theta, X, y)


# --- 1.2.4 Evaluating logistic regression ---
vals = np.array([45, 85])
vals = np.hstack((np.array([1]), vals))
prob = sigmoid(np.dot(theta, vals))
print(prob)
print(
    f"Probability of acceptence for exam1 score: `{vals[1]}` and exam2 score: `{vals[2]}`, is {prob * 100:.2f}%"  # noqa: E501
)


def predict(theta: Vector, x: Vector) -> Vector:
    """Predict class labels with a 0.5 probability threshold.

    Args:
        theta: (n+1,) fitted parameters.
        x: (m, n+1) design matrix, first column all ones.

    Returns:
        (m,) array of 1.0 (probability above 0.5) or 0.0.
    """
    htheta = sigmoid(np.dot(x, theta))
    return np.where(htheta > 0.5, 1.0, 0.0)


p = predict(theta, X)
print(f"Traing score accuracy: `{np.mean(p == y) * 100}`%")


# --- 2. Regularized logistic regression ---


# --- 2.1 Visualizing the data ---
def plot_data2(x: Vector, y: Vector) -> None:
    """Scatter plot of the microchip data, one marker per class.

    Args:
        x: (m, 2) microchip test 1 and test 2 results.
        y: (m,) labels, 1 = accepted, 0 = rejected.
    """
    pos = y == 1
    neg = y == 0

    plt.plot(x[pos, 0], x[pos, 1], "+", color="k", ms=7, mew=2, label="Accepted")
    plt.plot(x[neg, 0], x[neg, 1], "o", color="y", ms=7, mew=2, label="Rejected")
    plt.xlabel("Microchip test 1")
    plt.ylabel("Microchip test 2")
    plt.legend(loc="best")


data = np.loadtxt("data/ex2/data2.txt", delimiter=",")
x, y = data[:, :2], data[:, 2]
# plot_data2(x, y)
# plt.show()


# --- 2.2 Feature mapping ---
# A straight line cannot separate this data, so create more features from each point.
# A classifier trained on the higher-dimensional vector has a more complex decision
# boundary, which looks nonlinear when drawn in the original 2-D plot.
def feature_map(x1: Vector, x2: Vector, degrees: int = 6) -> Vector:
    """Map two features to all polynomial terms up to the given degree.

    Produces [1, x1, x2, x1^2, x1*x2, x2^2, ..., x2^degrees].

    Args:
        x1: (m,) first feature.
        x2: (m,) second feature.
        degrees: highest polynomial degree.

    Returns:
        (m, 28) matrix for degree 6, first column all ones.
    """
    m = len(x1)
    x = np.ones((m, 1))
    for i in range(1, degrees + 1):
        for j in range(i + 1):
            x = np.hstack((x, (x1 ** (i - j) * x2**j).reshape(m, 1)))
    return x


X = feature_map(x[:, 0], x[:, 1])  # (118, 2) -> (118, 28)


# --- 2.3 Regularized cost function and gradient ---
def compute_cost_reg(theta: Vector, x: Vector, y: Vector, lam: int) -> Vector:
    """Regularized logistic regression cost.

    Adds the penalty lam / (2m) * sum(theta_j^2) for j >= 1 to the log loss.
    theta_0 is not regularized.

    Args:
        theta: (n+1,) parameters.
        x: (m, n+1) design matrix, first column all ones.
        y: (m,) labels, 0 or 1.
        lam: regularization strength lambda.

    Returns:
        The scalar regularized cost.
    """
    lams = np.ones(len(theta)) * lam
    lams[0] = 0.0  # zero out first element to not regularize theta_0
    m = len(y)
    eps = 1e-15  # NOTE: tolerance for sigmoid function, fixes loss precision error

    htheta = sigmoid(np.dot(x, theta))

    term1 = np.dot(np.log(htheta + eps), y)
    term2 = np.dot(np.log(1 - htheta + eps), (1 - y))
    term3 = np.sum(lams * theta**2) / (2 * m)
    return -(term1 + term2) / m + term3


def compute_grad_reg(theta: Vector, x: Vector, y: Vector, lam: int) -> Vector:
    """Gradient of the regularized cost with respect to theta.

    Adds (lam / m) * theta_j to the plain gradient for j >= 1.
    theta_0 is not regularized.

    Args:
        theta: (n+1,) parameters.
        x: (m, n+1) design matrix, first column all ones.
        y: (m,) labels, 0 or 1.
        lam: regularization strength lambda.

    Returns:
        (n+1,) vector of partial derivatives dJ/dtheta_j.
    """
    lams = np.ones(len(theta)) * lam
    lams[0] = 0.0  # zero out first element to not regularize theta_0
    m = len(y)

    htheta = sigmoid(np.dot(x, theta))
    return (np.dot(x.T, (htheta - y)) + lams * theta) / m


initial_theta = np.zeros(X.shape[1])
lam = 1
J = compute_cost_reg(initial_theta, X, y, lam)
grad = compute_grad_reg(initial_theta, X, y, lam)

print(f"Cost at initial theta (zeros): {J}")
print(f"Gradient at initial theta (zeros):\n{grad}")

# --- 2.3.1 Learning parameters with scipy.optimize (BFGS) ---
theta = fmin_bfgs(
    compute_cost_reg,
    initial_theta,
    fprime=compute_grad_reg,
    maxiter=400,
    args=(X, y, lam),
    disp=True,
)
print(theta)


# --- 2.4 Plotting the decision boundary ---
def plot_decision_boundary_2(theta: Vector, x: Vector, y: Vector) -> None:
    """Plot the microchip data and the nonlinear decision boundary.

    Evaluates theta^T * feature_map(u, v) on a grid and draws the zero contour.

    Args:
        theta: (28,) fitted parameters for the mapped features.
        x: (m, 28) mapped design matrix; columns 1 and 2 are the original features.
        y: (m,) labels, 0 or 1.

    """
    plot_data2(x[:, 1:3], y)

    u = np.linspace(-1, 1.5, 50)
    v = np.linspace(-1, 1.5, 50)

    z = np.zeros((len(u), len(v)))
    for i in range(len(u)):
        for j in range(len(v)):
            z[i, j] = (feature_map(np.array([u[i]]), np.array([v[j]])) @ theta).item()

    plt.contour(u, v, z.T, levels=[0], colors="b")


# plotDecisionBoundary2(theta, X, y)
# plt.show()


# --- 2.5 Varying the regularization parameter ---
fig = plt.figure(figsize=(10, 10))
lams = [0, 0.01, 1, 100]
for ct, lam in enumerate(lams):
    theta = fmin_bfgs(
        compute_cost_reg,
        initial_theta,
        fprime=compute_grad_reg,
        maxiter=500,
        args=(X, y, lam),
        disp=False,
    )

    p = predict(theta, X)
    plt.subplot(2, 2, ct + 1)

    plot_decision_boundary_2(theta, X, y)
    plt.title(f"lambda = {lam:g}, train accuracy = {np.mean(p == y) * 100:3.3f}")
plt.show()
