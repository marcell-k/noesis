"""Multi-class classification and neural networks."""

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from scipy.optimize import fmin_cg

type Matrix = npt.NDArray[np.float64]
type Vector = npt.NDArray[np.float64]

# --- 1. Multi-class classification ---

# --- 1.1 Dataset ---
data = np.load("data/multi_class_classification/digits.npz")
X = data["X"]  # (5000, 400), one flattened 20x20 image per row
y = data["y"].flatten()  # (5000,)
y[y == 10] = 0  # MATLAB has no index 0, so the digit 0 is labeled 10; map it back to 0


# --- 1.2 Visualizing the data ---
def display_data(X: Matrix) -> None:
    """Show a 10x10 grid of randomly chosen digit images."""
    rng = np.random.default_rng()
    fig, axarr = plt.subplots(nrows=10, ncols=10, figsize=(10, 10))
    for i in range(10):
        for j in range(10):
            idx = rng.integers(X.shape[0])
            # MATLAB stores the pixels column by column, hence order="F"
            tmp = X[idx, :].reshape(20, 20, order="F")
            axarr[i, j].imshow(tmp, cmap="gray_r")
            axarr[i, j].axis("off")
    fig.subplots_adjust(hspace=0, wspace=0)


display_data(X)
plt.show()


# --- 1.3 Vectorizing regularized logistic regression ---
# NOTE: np.exp(-z) overflows for very negative z (RuntimeWarning). scipy.special.expit is safe.
def sigmoid(z: Matrix) -> Matrix:
    """Sigmoid g(z) = 1 / (1 + e^-z), applied element-wise."""
    return 1 / (1 + np.exp(-z))


def compute_cost_reg(theta: Vector, X: Matrix, y: Vector, lam: float) -> float:
    """Regularized logistic regression cost J(theta); theta_0 is not penalized."""
    lams = np.ones(len(theta)) * lam
    lams[0] = 0.0  # zero out first element to not regularize theta_0
    m = len(y)  # number of samples
    eps = 1e-15  # keeps both logs finite when h rounds to 0 or 1
    htheta = sigmoid(np.dot(X, theta))

    term1 = np.dot(np.log(htheta + eps), y)
    term2 = np.dot(np.log(1 - htheta + eps), (1 - y))
    term3 = np.sum(lams * theta**2) / (2 * m)
    return float(-(term1 + term2) / m + term3)


def compute_grad_reg(theta: Vector, X: Matrix, y: Vector, lam: float) -> Vector:
    """Gradient of the regularized cost with respect to theta."""
    lams = np.ones(len(theta)) * lam
    lams[0] = 0.0  # zero out first element to not regularize theta_0
    m = len(y)  # number of samples
    htheta = sigmoid(np.dot(X, theta))
    return (np.dot(X.T, (htheta - y)) + lams * theta) / m


# --- 1.4 One-vs-all classification ---
def one_vs_all(X: Matrix, y: Vector, num_labels: int, lam: float) -> Matrix:
    """Train one regularized logistic regression classifier per class.

    Args:
        X: (m, n) features, without the bias column.
        y: (m,) labels in 0..num_labels-1.
        num_labels: number of classes K.
        lam: regularization strength lambda.

    Returns:
        (num_labels, n+1) matrix, row k holds the parameters of classifier k.
    """
    m, n = X.shape
    all_theta = np.zeros((num_labels, n + 1))
    X = np.hstack((np.ones((m, 1)), X))  # add the bias column
    for k in range(num_labels):
        y_k = (y == k).astype(float)  # 1 for class k, 0 for all other classes
        all_theta[k, :] = fmin_cg(
            compute_cost_reg,
            all_theta[k, :],
            compute_grad_reg,
            (X, y_k, lam),
            maxiter=9000,
            disp=False,
        )
    return all_theta


# --- 1.4.1 One-vs-all prediction ---
def predict_one_vs_all(all_theta: Matrix, X: Matrix) -> npt.NDArray[np.intp]:
    """Predict the class whose classifier outputs the highest probability.

    Args:
        all_theta: (K, n+1) parameters, one row per class.
        X: (m, n) features, without the bias column.

    Returns:
        (m,) predicted labels in 0..K-1.
    """
    m = X.shape[0]
    X = np.hstack((np.ones((m, 1)), X))
    htheta = sigmoid(np.dot(X, all_theta.T))
    return np.argmax(htheta, axis=1)


lam = 0.1
all_theta = one_vs_all(X, y, 10, lam)
p = predict_one_vs_all(all_theta, X)
print(f"Training accuracy: {np.mean(y == p) * 100:.2f}%.")

# --- Misclassified examples ---
ic = np.flatnonzero(p != y)
plt.hist(y[ic], len(np.unique(y[ic])), range=(-0.5, 9.5))
plt.xlim(-0.5, 9.5)
plt.xlabel("Digit")
plt.ylabel("Number of incorrect predictions")
plt.show()


# --- 2. Neural networks ---

# --- 2.1 Model representation ---
weights = np.load("data/multi_class_classification/nn_weights.npz")
theta1 = weights["Theta1"]  # (25, 401) input -> hidden
theta2 = weights["Theta2"]  # (10, 26)  hidden -> output

# Reload the data: part 1 remapped the labels to 0..9, but the network was trained
# with labels 1..10, where 10 stands for the digit 0.
data = np.load("data/multi_class_classification/digits.npz")
X = data["X"]  # (5000, 400)
y = data["y"].flatten()  # (5000,)


# --- 2.2 Feedforward propagation and prediction ---
def add_bias(a: Matrix) -> Matrix:
    """Prepend a column of ones (the bias unit) to every row."""
    return np.hstack((np.ones((a.shape[0], 1)), a))


def predict_nn(theta1: Matrix, theta2: Matrix, X: Matrix) -> npt.NDArray[np.intp]:
    """Predict digit labels (1..10) with a forward pass through the trained network."""
    inputs = add_bias(X)  # (m, 401)
    hidden = add_bias(sigmoid(inputs @ theta1.T))  # (m, 26)
    output = sigmoid(hidden @ theta2.T)  # (m, 10)
    return np.argmax(output, axis=1) + 1


pred = predict_nn(theta1, theta2, X)
print(f"Training set accuracy: {np.mean(pred == y) * 100:.2f}%")
