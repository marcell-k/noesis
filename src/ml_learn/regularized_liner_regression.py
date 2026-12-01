import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import scipy.io as si
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import fmin_cg

from ml_learn.multi_class_classification_and_nn import weights

plt.rcParams["axes.formatter.limits"] = [-3, 3]
plt.rcParams["font.size"] = 12
plt.rcParams["axes.labelsize"] = 12

# --- 1. Regularized Linear Regression ---

# --- 1.1 Visualizing the data ---
type Array = npt.NDArray[np.float64]
a = si.loadmat("data/ex5/data.mat")
X: Array = np.array(a["X"], dtype=np.float64)
y: Array = np.array(a["y"].flatten(), np.float64)
Xval: Array = np.array(a["Xval"], dtype=np.float64)
yval: Array = np.array(a["yval"].flatten(), dtype=np.float64)
Xtest: Array = np.array(a["Xtest"], dtype=np.float64)
ytest: Array = np.array(a["ytest"].flatten(), dtype=np.float64)

# number of training examples
m: int = X.shape[0]

# plot the training data
plt.plot(X, y, "rx", mew=2)
plt.xlabel("Change in water level (x)")
plt.ylabel("Water flowing out of the dam (y)")
# plt.show()


# --- 1.2 Regularized linear regression cost function ---
def reg_linreg_cost(X: Array, y: Array, theta: Array, lam: float) -> tuple[float, Array]:
    m = len(y)
    lamarray = np.ones(len(theta)) * lam
    lamarray[0] = 0

    error = X @ theta - y

    J = float(1 / (2 * m) * (error @ error + lamarray @ theta**2))

    grad = (X.T @ error + lamarray * theta) / m

    return J, grad


# test cost function
theta = np.ones(2)
J, grad = reg_linreg_cost(np.hstack((np.ones((m, 1)), X)), y, theta, 1)
print(J, grad)


# --- 1.3 Fitting Linear Regression ---
def train_linreg(X: Array, y: Array, lam: float):
    initial_theta = np.zeros(X.shape[1])

    # create cost and grad functions
    def cost(x: Array) -> float:
        return reg_linreg_cost(X, y, x, lam)[0]

    def grad(x: Array) -> Array:
        return reg_linreg_cost(X, y, x, lam)[1]

    # minimize using fmincg
    theta = fmin_cg(cost, initial_theta, fprime=grad, maxiter=200, disp=False)
    return theta


# run on training set
lam = 0
Xnew = np.hstack((np.ones((m, 1)), X))
theta = train_linreg(Xnew, y, lam)
# plot results
plt.plot(X, y, "rx", mew=2)
plt.plot(X, np.dot(Xnew, theta))
plt.xlabel("Change in water level (x)")
plt.ylabel("Water flowing out of the dam (y)")
# plt.show()

# --- 2. Bias Variance ---


# --- 2.1 Learning curves ---
def learning_curve(X: Array, y: Array, Xval: Array, yval: Array, lam: float) -> tuple[Array, Array]:
    m = X.shape[0]

    error_train = np.zeros(m)
    error_val = np.zeros(m)

    for i in range(1, m + 1):
        # train on the first i examples, with regularization
        theta = train_linreg(X[:i, :], y[:i], lam)

        # evaluate WITHOUT regularization (lam = 0)
        error_train[i - 1] = reg_linreg_cost(X[:i, :], y[:i], theta, 0)[0]
        error_val[i - 1] = reg_linreg_cost(Xval, yval, theta, 0)[0]

    return error_train, error_val


lam = 0
Xval_new = np.hstack((np.ones((Xval.shape[0], 1)), Xval))
error_train, error_val = learning_curve(Xnew, y, Xval_new, yval, lam)

plt.figure()  # new figure so it doesn't draw over the earlier plots
plt.plot(range(1, m + 1), error_train, label="Train")
plt.plot(range(1, m + 1), error_val, label="Cross Validation")
plt.title("Learning curve for linear regression")
plt.xlabel("Number of training examples")
plt.ylabel("Error")
plt.legend()
# plt.show()


# --- 3. Polynomial regression ---
def poly_features(X: Array, p: int) -> Array:
    m = X.shape[0]
    Xpoly = np.zeros((m, p))
    Xpoly[:, 0] = X[:, 0]

    for ii in range(1, p):
        Xpoly[:, ii] = X[:, 0] ** (ii + 1)

    return Xpoly


def normalize_features(X: Array) -> tuple[Array, Array, Array]:
    # compute mean and standard deviation
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)

    X_norm = (X - mu) / sigma

    return X_norm, mu, sigma


def poly_fit(min_x: float, max_x: float, mu: Array, sigma: Array, theta: Array, p: int):

    x = np.arange(min_x - 15, max_x + 25, 0.05)
    x = np.reshape(x, (len(x), 1))

    # Map X and normalize
    X_poly = poly_features(x, p)
    X_poly = (X_poly - mu) / sigma
    X_poly = np.hstack((np.ones((X_poly.shape[0], 1)), X_poly))

    # plot
    plt.plot(x, np.dot(X_poly, theta))


p = 8

# Map X onto Polynomical Features and Normalize
X_poly = poly_features(X, p)
X_poly, mu, sigma = normalize_features(X_poly)
X_poly = np.hstack((np.ones((m, 1)), X_poly))

# Map X_poly_test and normalize
X_poly_test = poly_features(Xtest, p)
X_poly_test = (X_poly_test - mu) / sigma
X_poly_test = np.hstack((np.ones((X_poly_test.shape[0], 1)), X_poly_test))

# Map X_poly_val and normalize
X_poly_val = poly_features(Xval, p)
X_poly_val = (X_poly_val - mu) / sigma
X_poly_val = np.hstack((np.ones((X_poly_val.shape[0], 1)), X_poly_val))
# train model on training set
lam = 0
theta = train_linreg(X_poly, y, lam)

# learning curve
error_train, error_val = learning_curve(X_poly, y, X_poly_val, yval, lam)

# plot fit
plt.figure()
plt.plot(X, y, "rx", mew=2)
poly_fit(np.min(X), np.max(X), mu, sigma, theta, p)
plt.xlabel("Change in water level (x)")
plt.ylabel("Water flowing out of the dam (y)")
plt.title(f"Polynomial Regression Fit (lambda = {lam:f})")
# plt.show()

# plot learning curve
plt.figure()
plt.plot(np.linspace(0, m, m), error_train, label="Train")
plt.plot(np.linspace(0, m, m), error_val, label="Cross Validation")
plt.xlabel("Number of training examples")
plt.ylabel("Error")
plt.legend()
# plt.show()


# --- 3.2 Adjusting the regularization parameter ---
# train model on training set
lams = [0, 1, 100]

for lam in lams:
    theta = train_linreg(X_poly, y, lam)

    # learning curve
    error_train, error_val = learning_curve(X_poly, y, X_poly_val, yval, lam)

    fig = plt.figure(figsize=(8, 4))

    # plot fit
    ax = plt.subplot(121)
    ax.plot(X, y, "rx", mew=2)
    poly_fit(np.min(X), np.max(X), mu, sigma, theta, p)
    ax.set_xlabel("Change in water level (x)")
    ax.set_ylabel("Water flowing out of the dam (y)")

    # plot learning curve
    ax = plt.subplot(122)
    ax.plot(np.linspace(0, m, m), error_train, label="Train")
    ax.plot(np.linspace(0, m, m), error_val, label="Cross Validation")
    ax.set_xlabel("Number of training examples")
    ax.set_ylabel("Error")
    ax.legend()

    plt.suptitle(f"Polynomial Regression Fit (lambda = {lam:f})")
plt.show()


# --- 3.3 Selecting using cross validation ---


def validation_curve(X, y, Xval, yval):
    lams = [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]

    error_train = np.zeros(len(lams))
    error_val = np.zeros(len(lams))

    for ct, lam in enumerate(lams):
        # compute theta for traning set
        theta = train_linreg(X, y, lam)

        # training/validation error
        error_train[ct] = reg_linreg_cost(X, y, theta, 0)[0]
        error_val[ct] = reg_linreg_cost(Xval, yval, theta, 0)[0]

    return np.array(lams), error_train, error_val


lams, error_train, error_val = validation_curve(X_poly, y, X_poly_val, yval)
plt.plot(lams, error_train, label="Train")
plt.plot(lams, error_val, label="Cross Validation")
plt.xlabel("lambda")
plt.ylabel("Error")
plt.legend(loc="best")
plt.show()

# train model on training set
lam = 3
theta = train_linreg(X_poly, y, lam)

# learning curve
error_train, error_val = learning_curve(X_poly, y, X_poly_val, yval, lam)

fig = plt.figure(figsize=(8, 4))

# plot fit
ax = plt.subplot(121)
ax.plot(X, y, "rx", mew=2)
poly_fit(np.min(X), np.max(X), mu, sigma, theta, p)
ax.set_xlabel("Change in water level (x)")
ax.set_ylabel("Water flowing out of the dam (y)")

# plot learning curve
ax = plt.subplot(122)
ax.plot(np.linspace(0, m, m), error_train, label="Train")
ax.plot(np.linspace(0, m, m), error_val, label="Cross Validation")
ax.set_xlabel("Number of training examples")
ax.set_ylabel("Error")
ax.legend()

plt.suptitle(f"Polynomial Regression Fit (lambda = {lam:f})")
# train model on training set
lam = 3
theta = train_linreg(X_poly, y, lam)

# learning curve
error_train, error_val = learning_curve(X_poly, y, X_poly_val, yval, lam)

fig = plt.figure(figsize=(8, 4))

# plot fit
ax = plt.subplot(121)
ax.plot(X, y, "rx", mew=2)
poly_fit(np.min(X), np.max(X), mu, sigma, theta, p)
ax.set_xlabel("Change in water level (x)")
ax.set_ylabel("Water flowing out of the dam (y)")

# plot learning curve
ax = plt.subplot(122)
ax.plot(np.linspace(0, m, m), error_train, label="Train")
ax.plot(np.linspace(0, m, m), error_val, label="Cross Validation")
ax.set_xlabel("Number of training examples")
ax.set_ylabel("Error")
ax.legend()

plt.suptitle(f"Polynomial Regression Fit (lambda = {lam:f})")
plt.show()


# --- 3.4 Computing test set error ---
lam = 3
print(reg_linreg_cost(X_poly_test, ytest, theta, 0)[0])


# --- 3.5 Randomly selected learning curves ---
def learning_curve_random(X, y, Xval, yval, lam):
    m = X.shape[0]
    nreal = 50

    error_train = np.zeros(m)
    error_val = np.zeros(m)

    # compute training error over subset of training set
    for ct, ii in enumerate(range(1, m + 1)):
        train_tmp = np.zeros(nreal)
        val_tmp = np.zeros(nreal)
        for jj in range(nreal):
            ind = np.random.choice(np.arange(0, m), size=ii, replace=False)

            # compute theta for traning subset
            theta = train_linreg(X[ind, :], y[ind], lam)

            # training/validation error
            train_tmp[jj] = reg_linreg_cost(X[ind, :], y[ind], theta, 0)[0]
            val_tmp[jj] = reg_linreg_cost(Xval, yval, theta, 0)[0]

        error_train[ct] = train_tmp.mean()
        error_val[ct] = val_tmp.mean()

    return error_train, error_val


# train model on training set
lams = [0.01, 3]

for lam in lams:
    theta = train_linreg(X_poly, y, lam)

    # learning curve
    error_train, error_val = learning_curve_random(X_poly, y, X_poly_val, yval, lam)

    fig = plt.figure(figsize=(8, 4))

    # plot fit
    ax = plt.subplot(121)
    ax.plot(X, y, "rx", mew=2)
    poly_fit(np.min(X), np.max(X), mu, sigma, theta, p)
    ax.set_xlabel("Change in water level (x)")
    ax.set_ylabel("Water flowing out of the dam (y)")

    # plot learning curve
    ax = plt.subplot(122)
    ax.plot(np.linspace(0, m, m), error_train, label="Train")
    ax.plot(np.linspace(0, m, m), error_val, label="Cross Validation")
    ax.set_xlabel("Number of training examples")
    ax.set_ylabel("Error")
    ax.legend()

    plt.suptitle(f"Polynomial Regression Fit (lambda = {lam:f})")
plt.show()
