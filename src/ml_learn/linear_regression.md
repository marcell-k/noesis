# Linear Regression: Math and Plots

## Symbols

| Symbol | Name | Meaning |
|---|---|---|
| `m`, `n` | examples, features | rows of training data; inputs per example |
| `x⁽ⁱ⁾`, `y⁽ⁱ⁾` | input, target | features and true output of example i |
| `θ` | parameters | weights the model learns; `θ₀` is the intercept |
| `h_θ(x)` | hypothesis | the model's prediction for input x |
| `J(θ)` | cost | average squared prediction error, to be minimized |
| `α` | learning rate | step size of gradient descent |
| `X` | design matrix | m × (n+1), one example per row, first column all 1s |
| `μⱼ`, `σⱼ` | mean, standard deviation | training statistics of feature j |

## 1. One variable

Data: city population `x` (10,000s) and food truck profit `y` (\$10,000s), `m` training examples.

![Scatter plot of training data](../../data/linear_regression/images/ex1_fig_scatter.png)

**Hypothesis** (with `x₀ = 1` for the intercept):

![Hypothesis h(theta) = theta transpose x](../../data/linear_regression/images/math/eq_hypothesis_1var.png)

**Cost function:**

![Cost function J(theta)](../../data/linear_regression/images/math/eq_cost.png)

**Gradient descent** (update all `j` simultaneously, learning rate `α`):

![Gradient descent update rule](../../data/linear_regression/images/math/eq_gradient_descent.png)

Vectorized:

![Vectorized gradient descent update](../../data/linear_regression/images/math/eq_gradient_descent_vec.png)

![Training data with the fitted line](../../data/linear_regression/images/ex1_fig_fit.png)

**Cost surface.** `J(θ)` is bowl-shaped with a single global minimum, at the `(θ₀, θ₁)` that gradient descent converges to.

![Cost surface J(theta)](../../data/linear_regression/images/ex1_fig_surface.png)

![Cost contours with the gradient descent solution](../../data/linear_regression/images/ex1_fig_contour.png)

## 2. Multiple variables

Features `x₁, …, xₙ` (size, bedrooms), target `y` (price). Cost and update rule keep the same form, with `X ∈ ℝ^(m×(n+1))`:

![Hypothesis for multiple variables](../../data/linear_regression/images/math/eq_hypothesis_multi.png)

**Feature normalization.** For each feature `j`, with training mean `μⱼ` and sample standard deviation `σⱼ` (`ddof = 1`):

![Feature normalization](../../data/linear_regression/images/math/eq_feature_normalization.png)

A new input is scaled with the same `μⱼ, σⱼ` before predicting.

**Learning rate.** Too small `α` converges slowly. Too large `α` makes `J` grow or diverge. Every rate starts from `θ = 0`.

![Convergence of gradient descent at alpha = 0.01](../../data/linear_regression/images/ex1_fig_convergence.png)

![Effect of the learning rate](../../data/linear_regression/images/ex1_fig_learning_rates.png)

**Normal equation** (closed form, no scaling or iteration needed, but `X` still includes the column of ones):

![Normal equation](../../data/linear_regression/images/math/eq_normal_equation.png)

## Reference values

| Quantity | Value |
|---|---|
| `J(θ)` at `θ = [0, 0]`, part 1 | about 32.07 |
| `θ` after 1500 steps, `α = 0.01`, part 1 | about `[-3.63, 1.17]` |
| price of 1650 sq-ft, 3 bedroom house, normal equation | about \$293,081 |

Values are from the course exercise; check them against your own output.
