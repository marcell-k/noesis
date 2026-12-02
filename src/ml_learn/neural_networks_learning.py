"""Neural network learning (backpropagation)."""

lazy from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

type Matrix = npt.NDArray[np.float64]
type Vector = npt.NDArray[np.float64]


rng = np.random.default_rng(0)

# --- Dataset ---
data = np.load("data/multi_class_classification/digits.npz")
X = data["X"]  # (5000, 400), one flattened 20x20 image per row
y = data["y"].flatten()  # (5000,) labels 1..10, where 10 stands for the digit 0


# --- 1.1 Visualizing the data ---
def display_data(X: Matrix, n_rows: int = 10, n_cols: int = 10, *, shuffle: bool = True) -> None:
    """Show a grid of 20x20 images, one per row of X."""
    count = n_rows * n_cols
    picks = rng.choice(X.shape[0], size=count, replace=False) if shuffle else np.arange(count)
    fig, axarr = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(n_cols, n_rows))
    for ax, idx in zip(axarr.flat, picks, strict=True):
        # MATLAB stores the pixels column by column, hence order="F"
        ax.imshow(X[idx].reshape(20, 20, order="F"), cmap="gray_r")
        ax.axis("off")
    fig.subplots_adjust(hspace=0, wspace=0)


# display_data(X)
# plt.show()


# --- Helpers ---
def add_bias(a: Matrix) -> Matrix:
    """Prepend a column of ones (the bias unit) to every row."""
    return np.hstack((np.ones((a.shape[0], 1)), a))


# NOTE: np.exp(-z) overflows for very negative z (RuntimeWarning). scipy.special.expit is safe.
def sigmoid(z: Matrix) -> Matrix:
    """Sigmoid g(z) = 1 / (1 + e^-z), applied element-wise."""
    return 1 / (1 + np.exp(-z))


def sigmoid_gradient(z: Matrix) -> Matrix:
    """Derivative of the sigmoid, g'(z) = g(z) * (1 - g(z))."""
    s = sigmoid(z)
    return s * (1 - s)


def one_hot(y: npt.NDArray[np.integer], num_labels: int) -> Matrix:
    """Turn labels 1..K into an (m, K) matrix with a single 1 per row."""
    Y = np.zeros((len(y), num_labels))
    Y[np.arange(len(y)), y.astype(int) - 1] = 1.0
    return Y


def unroll(theta1: Matrix, theta2: Matrix) -> Vector:
    """Flatten both weight matrices into one parameter vector."""
    return np.concatenate((theta1.ravel(order="F"), theta2.ravel(order="F")))


def roll(
    params: Vector, input_layer_size: int, hidden_layer_size: int, num_labels: int
) -> tuple[Matrix, Matrix]:
    """Undo `unroll`: split a parameter vector back into theta1 and theta2."""
    split = hidden_layer_size * (input_layer_size + 1)
    theta1 = params[:split].reshape(hidden_layer_size, input_layer_size + 1, order="F")
    theta2 = params[split:].reshape(num_labels, hidden_layer_size + 1, order="F")
    return theta1, theta2


# --- 1.2 Model representation ---
weights = np.load("data/multi_class_classification/nn_weights.npz")
theta1 = weights["Theta1"]  # (25, 401) input -> hidden
theta2 = weights["Theta2"]  # (10, 26)  hidden -> output
nn_params = unroll(theta1, theta2)

input_layer_size = 400  # 20x20 pixels
hidden_layer_size = 25
num_labels = 10
Y = one_hot(y, num_labels)  # (5000, 10)


# --- 1.3 Feedforward and cost function (with backpropagation, see 2.3) ---
def cost_and_gradient(
    theta1: Matrix, theta2: Matrix, X: Matrix, Y: Matrix, lam: float
) -> tuple[float, Vector]:
    """Regularized cost J and its gradient, computed with backpropagation."""
    m = X.shape[0]
    eps = 1e-15  # keeps both logs finite when h rounds to 0 or 1

    # feedforward
    a1 = add_bias(X)  # (m, 401)
    z2 = a1 @ theta1.T  # (m, 25)
    a2 = add_bias(sigmoid(z2))  # (m, 26)
    z3 = a2 @ theta2.T  # (m, 10)
    h = sigmoid(z3)  # (m, 10), the network output

    # backpropagation
    delta3 = h - Y  # (m, 10) output error
    delta2 = (delta3 @ theta2)[:, 1:] * sigmoid_gradient(z2)  # (m, 25) hidden error
    theta1_grad = 1 / m * (delta2.T @ a1)  # (25, 401)
    theta2_grad = 1 / m * (delta3.T @ a2)  # (10, 26)

    # regularization, bias columns excluded
    theta1_grad[:, 1:] += lam / m * theta1[:, 1:]
    theta2_grad[:, 1:] += lam / m * theta2[:, 1:]

    # cost: log loss over all outputs, plus the penalty on the non-bias weights
    log_loss = np.sum(np.log(h + eps) * Y) + np.sum(np.log(1 - h + eps) * (1 - Y))
    penalty = lam / 2 * (np.sum(theta1[:, 1:] ** 2) + np.sum(theta2[:, 1:] ** 2))
    cost = float(-log_loss / m + penalty / m)

    return cost, unroll(theta1_grad, theta2_grad)


def nn_cost_function(
    params: Vector,
    input_layer_size: int,
    hidden_layer_size: int,
    num_labels: int,
    X: Matrix,
    Y: Matrix,
    lam: float,
) -> tuple[float, Vector]:
    """Cost and gradient for an unrolled parameter vector, the form optimizers expect."""
    theta1, theta2 = roll(params, input_layer_size, hidden_layer_size, num_labels)
    return cost_and_gradient(theta1, theta2, X, Y, lam)


J, grad = nn_cost_function(nn_params, input_layer_size, hidden_layer_size, num_labels, X, Y, 0)
print(f"Cost at the pretrained parameters (lambda = 0): {J:.6f}")  # about 0.287629

# --- 1.4 Regularized cost function ---
J, grad = nn_cost_function(nn_params, input_layer_size, hidden_layer_size, num_labels, X, Y, 1)
print(f"Cost at the pretrained parameters (lambda = 1): {J:.6f}, gradient shape {grad.shape}")
# about 0.383770


# --- 2.1 Sigmoid gradient ---
print(f"sigmoid_gradient(0) = {sigmoid_gradient(np.array(0.0))}")  # exactly 0.25


# --- 2.2 Random initialization ---
def rand_initialize_weights(
    l_in: int, l_out: int, rng: np.random.Generator = rng, epsilon: float = 0.12
) -> Matrix:
    """Random weights, uniform in [-epsilon, epsilon], to break the symmetry between units.

    Rule of thumb: epsilon = sqrt(6) / sqrt(l_in + l_out). That is about 0.12 for the
    400 -> 25 layer but about 0.41 for 25 -> 10. The exercise uses 0.12 for both.

    Args:
        l_in: number of units in the layer before (without the bias unit).
        l_out: number of units in the layer after.
        rng: random number generator to draw from.
        epsilon: half-width of the interval.

    Returns:
        (l_out, 1 + l_in) matrix, the extra column is for the bias unit.
    """
    return rng.random((l_out, 1 + l_in)) * 2 * epsilon - epsilon


# --- 2.4 Gradient checking ---
def compute_numerical_gradient(
    cost_fn: Callable[[Vector], float], theta: Vector, eps: float = 1e-4
) -> Vector:
    """Approximate the gradient with central differences, (J(t + e) - J(t - e)) / 2e."""
    num_grad = np.zeros(len(theta))
    perturb = np.zeros(len(theta))
    for i in range(len(theta)):
        perturb[i] = eps
        num_grad[i] = (cost_fn(theta + perturb) - cost_fn(theta - perturb)) / (2 * eps)
        perturb[i] = 0.0
    return num_grad


def check_nn_gradients(lam: float = 0.0, seed: int = 0) -> float:
    """Compare backpropagation with numerical gradients on a tiny random network.

    Prints both gradients side by side. If backpropagation is right, the relative
    difference is tiny, below about 1e-9.

    Args:
        lam: regularization strength lambda.
        seed: seed of the random generator that makes the test network and data.

    Returns:
        The relative difference ||num - grad|| / ||num + grad||.
    """
    test_rng = np.random.default_rng(seed)
    input_size, hidden_size, labels, m = 3, 5, 3, 5

    test_theta1 = rand_initialize_weights(input_size, hidden_size, test_rng)
    test_theta2 = rand_initialize_weights(hidden_size, labels, test_rng)
    X_test = test_rng.uniform(-0.12, 0.12, (m, input_size))
    Y_test = one_hot(1 + np.arange(m) % labels, labels)

    params = unroll(test_theta1, test_theta2)
    args = (input_size, hidden_size, labels, X_test, Y_test, lam)
    _, grad = nn_cost_function(params, *args)
    num_grad = compute_numerical_gradient(lambda p: nn_cost_function(p, *args)[0], params)

    for i, (g, ng) in enumerate(zip(grad, num_grad, strict=True)):
        print(f"{i:3d}  {g: .10f}  {ng: .10f}  {abs(g - ng):.2e}")
    rel_diff = float(np.linalg.norm(num_grad - grad) / np.linalg.norm(num_grad + grad))
    print(f"Relative difference: {rel_diff:.2e} (should be below ~1e-9)")
    return rel_diff


check_nn_gradients()

# --- 2.5 Regularized neural networks ---
check_nn_gradients(3)


# --- 2.6 Learning parameters ---
def predict_nn(theta1: Matrix, theta2: Matrix, X: Matrix) -> npt.NDArray[np.intp]:
    """Predict digit labels with a forward pass through the network.

    Args:
        theta1: (hidden, input + 1) weights, input layer -> hidden layer.
        theta2: (labels, hidden + 1) weights, hidden layer -> output layer.
        X: (m, input) features, without the bias column.

    Returns:
        (m,) labels in 1..K, where 10 stands for the digit 0.
    """
    inputs = add_bias(X)  # (m, 401)
    hidden = add_bias(sigmoid(inputs @ theta1.T))  # (m, 26)
    output = sigmoid(hidden @ theta2.T)  # (m, 10)
    return np.argmax(output, axis=1) + 1


lam = 1
max_iter = 400

init_params = unroll(
    rand_initialize_weights(input_layer_size, hidden_layer_size),
    rand_initialize_weights(hidden_layer_size, num_labels),
)
# jac=True means the function returns (cost, gradient), so both are computed in one pass
result = minimize(
    nn_cost_function,
    init_params,
    args=(input_layer_size, hidden_layer_size, num_labels, X, Y, lam),
    jac=True,
    method="CG",
    options={"maxiter": max_iter},
)
theta1, theta2 = roll(result.x, input_layer_size, hidden_layer_size, num_labels)

pred = predict_nn(theta1, theta2, X)
print(f"Training set accuracy: {np.mean(pred == y) * 100:.2f}%")


# --- 3. Visualizing the hidden layer ---
# each hidden unit's 400 input weights, shown as a 20x20 image
display_data(theta1[:, 1:], n_rows=5, n_cols=5, shuffle=False)
plt.suptitle("Hidden layer weights (25 units)")
plt.show()
