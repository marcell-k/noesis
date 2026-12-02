# Logistic Regression: Math and Plots

## Symbols

| Symbol | Name | Meaning |
|---|---|---|
| `m`, `n` | examples, features | rows of training data; inputs per example |
| `x⁽ⁱ⁾`, `y⁽ⁱ⁾` | input, label | features and class (0 or 1) of example i |
| `θ` | parameters | weights the model learns; `θ₀` is the intercept |
| `g(z)` | sigmoid | maps the score `z = θᵀx` into (0, 1) |
| `h_θ(x)` | hypothesis | predicted probability that `y = 1` |
| `J(θ)` | cost | average log loss, to be minimized |
| `λ` | regularization strength | penalty on large weights |
| `X` | design matrix | m × (n+1), one example per row, first column all 1s |

## 1. Logistic regression

Data: two exam scores `x₁, x₂` per applicant and a label `y` (1 = admitted, 0 = not admitted), `m` training examples.

![Scatter plot of training data](../../data/logistic_regression/images/ex2_fig_exam_scatter.png)

**Hypothesis:** a linear score passed through the sigmoid, so the output is a probability.

![Hypothesis h(theta) = g(theta transpose x)](../../data/logistic_regression/images/math/eq_hypothesis.png)

**Sigmoid function:**

![Sigmoid function g(z)](../../data/logistic_regression/images/math/eq_sigmoid.png)

Close to 1 for large positive `z`, close to 0 for large negative `z`, exactly 0.5 at `z = 0`.

![Sigmoid curve](../../data/logistic_regression/images/ex2_fig_sigmoid.png)

**Cost function** (log loss):

![Cost function J(theta)](../../data/logistic_regression/images/math/eq_cost.png)

**Gradient** (same form as linear regression, but `h_θ(x)` is the sigmoid of `θᵀx`):

![Gradient of the cost](../../data/logistic_regression/images/math/eq_gradient.png)

Vectorized:

![Vectorized gradient](../../data/logistic_regression/images/math/eq_gradient_vec.png)

**Prediction.** Classify as 1 when the probability is at least 0.5, same as `θᵀx ≥ 0`:

![Prediction rule](../../data/logistic_regression/images/math/eq_prediction.png)

**Decision boundary.** With two features, the line where the score is exactly 0:

![Linear decision boundary](../../data/logistic_regression/images/math/eq_boundary_linear.png)

![Training data with decision boundary](../../data/logistic_regression/images/ex2_fig_exam_boundary.png)

## 2. Regularized logistic regression

Data: two microchip test results `x₁, x₂` and a label `y` (1 = accepted, 0 = rejected).

![Scatter plot of microchip data](../../data/logistic_regression/images/ex2_fig_chip_scatter.png)

No straight line separates the classes.

**Feature mapping** (`feature_map` in code). Map the two features to all polynomial terms up to degree 6, giving a 28-dimensional vector. The boundary is then a curve in the original 2-D plot:

![Feature mapping](../../data/logistic_regression/images/math/eq_feature_map.png)

More features fit better but overfit more easily, which regularization counters.

**Regularized cost.** The penalty sums over `j = 1 … n`, so `θ₀` is **not** regularized:

![Regularized cost function](../../data/logistic_regression/images/math/eq_cost_reg.png)

**Regularized gradient:**

![Gradient for j = 0](../../data/logistic_regression/images/math/eq_gradient_reg_j0.png)

![Gradient for j >= 1](../../data/logistic_regression/images/math/eq_gradient_reg_j1.png)

**Effect of `λ`.**

- Small `λ` (including 0): boundary bends to catch almost every training point, overfits.
- Moderate `λ`: smooth boundary that still separates well.
- Very large `λ`: weights squeezed toward 0, boundary too simple, underfits.

![Decision boundary, lambda = 0](../../data/logistic_regression/images/ex2_fig_chip_lambda_0.png)

![Decision boundary, lambda = 1](../../data/logistic_regression/images/ex2_fig_chip_lambda_1.png)

![Decision boundary, lambda = 100](../../data/logistic_regression/images/ex2_fig_chip_lambda_100.png)

## Reference values

| Quantity | Value |
|---|---|
| cost at `θ = 0`, exam data | about 0.693 |
| gradient at `θ = 0`, exam data | about `[-0.1, -12.01, -11.26]` |
| cost at fitted `θ`, exam data | about 0.203 |
| fitted `θ`, exam data | about `[-25.16, 0.206, 0.202]` |
| admission probability, scores 45 and 85 | about 0.776 |
| training accuracy, exam data | about 89% |
| cost at `θ = 0`, `λ = 1`, microchip data | about 0.693 |

Values are from the course exercise; check them against your own output.
