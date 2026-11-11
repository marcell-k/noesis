# Linear Regression: Math and Plots

## Symbols

| Symbol | Name | Meaning |
|---|---|---|
| `m` | number of examples | how many rows of training data (cities, houses) |
| `n` | number of features | inputs per example (1 for part 1, 2 for part 2) |
| `x⁽ⁱ⁾` | input | features of the i-th training example |
| `xⱼ⁽ⁱ⁾` | feature j | value of feature j in example i |
| `x₀` | intercept feature | always 1, so θ₀ acts like any other weight |
| `y⁽ⁱ⁾` | target | the true output of example i (profit, price) |
| `θ` | parameters | the vector of weights the model learns |
| `θ₀` | intercept | prediction when all features are 0 |
| `θ₁, …, θₙ` | weights / slopes | change in prediction per unit of each feature |
| `h_θ(x)` | hypothesis | the model's prediction for input x |
| `J(θ)` | cost | average squared prediction error, to be minimized |
| `α` | learning rate | step size of gradient descent |
| `X` | design matrix | m × (n+1) matrix, one example per row, first column all 1s |
| `y` (vector) | target vector | all m targets stacked, length m |
| `Xᵀ` | transpose | X with rows and columns swapped |
| `(XᵀX)⁻¹` | inverse | matrix inverse used in the normal equation |
| `μⱼ` | mean | training mean of feature j |
| `σⱼ` | standard deviation | training spread of feature j |
| `:=` | assignment | "update to", not an equation |
| `Σ` | sum | add up the terms over i = 1 … m |

## 1. One variable

Data: city population `x` (10,000s) and food truck profit `y` (\$10,000s), `m` training examples.

![Scatter plot of training data](../../data/ex1/images/ex1_fig_scatter.png)

**Hypothesis** (with `x₀ = 1` for the intercept):

![Hypothesis h(theta) = theta transpose x](../../data/ex1/images/math/eq_hypothesis_1var.png)

**Cost function:**

![Cost function J(theta)](../../data/ex1/images/math/eq_cost.png)

**Gradient descent** (update all `j` simultaneously, learning rate `α`):

![Gradient descent update rule](../../data/ex1/images/math/eq_gradient_descent.png)

Vectorized:

![Vectorized gradient descent update](../../data/ex1/images/math/eq_gradient_descent_vec.png)

Result: the fitted line `h_θ(x)` over the data.

![Training data with the fitted line](../../data/ex1/images/ex1_fig_fit.png)

**Cost surface.** `J(θ)` is bowl-shaped with a single global minimum, at the `(θ₀, θ₁)` that gradient descent converges to.

![Cost surface J(theta)](../../data/ex1/images/ex1_fig_surface.png)

![Cost contours with the gradient descent solution](../../data/ex1/images/ex1_fig_contour.png)

## 2. Multiple variables

Features `x₁, …, xₙ` (size, bedrooms), target `y` (price). The hypothesis, cost, and update rule keep the same form, with `X ∈ ℝ^(m×(n+1))`:

![Hypothesis for multiple variables](../../data/ex1/images/math/eq_hypothesis_multi.png)

**Feature normalization.** For each feature `j`, with training mean `μⱼ` and standard deviation `σⱼ`:

![Feature normalization](../../data/ex1/images/math/eq_feature_normalization.png)

A new input is scaled with the same `μⱼ, σⱼ` before predicting.

**Learning rate.** Too small `α` converges slowly. Too large `α` makes `J` grow or diverge.

![Convergence of gradient descent at alpha = 0.01](../../data/ex1/images/ex1_fig_convergence.png)

![Effect of the learning rate](../../data/ex1/images/ex1_fig_learning_rates.png)

**Normal equation** (closed form, no scaling or iteration needed, but `X` still includes the column of ones):

![Normal equation](../../data/ex1/images/math/eq_normal_equation.png)
