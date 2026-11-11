# Logistic Regression: Math and Plots

## Symbols

| Symbol       | Name                    | Meaning                                                    |
| ------------ | ----------------------- | ---------------------------------------------------------- |
| `m`          | number of examples      | how many rows of training data (applicants, chips)         |
| `n`          | number of features      | inputs per example, not counting the intercept             |
| `x⁽ⁱ⁾`       | input                   | features of the i-th training example                      |
| `xⱼ⁽ⁱ⁾`      | feature j               | value of feature j in example i                            |
| `x₁, x₂`     | the two features        | exam 1 and exam 2 scores, or microchip test 1 and test 2   |
| `y⁽ⁱ⁾`       | label                   | the true class of example i, either 0 or 1                 |
| `ŷ`          | predicted class         | the 0 or 1 the model outputs                               |
| `θ`          | parameters              | the vector of weights the model learns                     |
| `θ₀`         | intercept               | the bias weight, multiplies `x₀ = 1`                       |
| `z`          | linear score            | `θᵀx`, the input to the sigmoid                            |
| `g(z)`       | sigmoid                 | squashes any real number into (0, 1)                       |
| `h_θ(x)`     | hypothesis              | predicted probability that `y = 1`                         |
| `J(θ)`       | cost                    | average log loss, to be minimized                          |
| `∂J/∂θⱼ`     | partial derivative      | how the cost changes with weight `θⱼ`                      |
| `∇J(θ)`      | gradient                | vector of all the partial derivatives                      |
| `λ`          | regularization strength | how strongly large weights are penalized                   |
| `X`          | design matrix           | m × (n+1) matrix, one example per row, first column all 1s |
| `y` (vector) | label vector            | all m labels stacked                                       |
| `mapFeature` | feature mapping         | turns `(x₁, x₂)` into all polynomial terms up to degree 6  |
| `log`        | natural logarithm       | base e                                                     |
| `Σ`          | sum                     | add up the terms                                           |

## 1. Logistic regression

Data: two exam scores `x₁, x₂` per applicant and a label `y` (1 = admitted, 0 = not admitted), `m` training examples.

![Scatter plot of training data](../../data/ex2/images/ex2_fig_exam_scatter.png)

**Hypothesis:** a linear score passed through the sigmoid, so the output is a probability.

![Hypothesis h(theta) = g(theta transpose x)](../../data/ex2/images/math/eq_hypothesis.png)

**Sigmoid function:**

![Sigmoid function g(z)](../../data/ex2/images/math/eq_sigmoid.png)

Close to 1 for large positive `z`, close to 0 for large negative `z`, and exactly 0.5 at `z = 0`.

![Sigmoid curve](../../data/ex2/images/ex2_fig_sigmoid.png)

**Cost function** (log loss):

![Cost function J(theta)](../../data/ex2/images/math/eq_cost.png)

**Gradient:**

![Gradient of the cost](../../data/ex2/images/math/eq_gradient.png)

Vectorized:

![Vectorized gradient](../../data/ex2/images/math/eq_gradient_vec.png)

The gradient has the same form as in linear regression, but `h_θ(x)` is now the sigmoid of `θᵀx`, so it is a different function.

**Prediction.** Classify as 1 when the probability is at least 0.5, which is the same as `θᵀx ≥ 0`:

![Prediction rule](../../data/ex2/images/math/eq_prediction.png)

**Decision boundary.** With two features it is the straight line where the score is exactly 0:

![Linear decision boundary](../../data/ex2/images/math/eq_boundary_linear.png)

![Training data with decision boundary](../../data/ex2/images/ex2_fig_exam_boundary.png)

## 2. Regularized logistic regression

Data: two microchip test results `x₁, x₂` and a label `y` (1 = accepted, 0 = rejected).

![Scatter plot of microchip data](../../data/ex2/images/ex2_fig_chip_scatter.png)

No straight line separates the two classes, so a linear boundary will not fit well.

**Feature mapping.** Map the two features to all polynomial terms up to degree 6, giving a 28-dimensional vector. The boundary is then a curve in the original 2-D plot:

![Feature mapping](../../data/ex2/images/math/eq_feature_map.png)

More features fit the data better but overfit more easily, which is what regularization counters.

**Regularized cost.** The penalty sums over `j = 1 … n`, so `θ₀` is **not** regularized:

![Regularized cost function](../../data/ex2/images/math/eq_cost_reg.png)

**Regularized gradient:**

![Gradient for j = 0](../../data/ex2/images/math/eq_gradient_reg_j0.png)

![Gradient for j >= 1](../../data/ex2/images/math/eq_gradient_reg_j1.png)

**Effect of `λ`.**

- Small `λ` (including 0): the boundary bends to catch almost every training point and overfits.
- Moderate `λ`: a smooth boundary that still separates the classes well.
- Very large `λ`: weights are squeezed toward 0, the boundary is too simple and underfits.

![Decision boundary, lambda = 0](../../data/ex2/images/ex2_fig_chip_lambda_0.png)

![Decision boundary, lambda = 1](../../data/ex2/images/ex2_fig_chip_lambda_1.png)

![Decision boundary, lambda = 100](../../data/ex2/images/ex2_fig_chip_lambda_100.png)
