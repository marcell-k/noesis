# Regularized Linear Regression and Bias vs. Variance: Math and Plots

## Symbols

| Symbol | Meaning |
|---|---|
| `m`, `n` | training examples (12), features (1) |
| `x⁽ⁱ⁾`, `y⁽ⁱ⁾` | water-level change; dam outflow |
| `X`, `y` | training set (12) |
| `Xval`, `yval` | cross validation set (21), picks `λ` |
| `Xtest`, `ytest` | test set (21), final estimate |
| `θ` | weights `[θ₀, θ₁, …]`; `θ₀` not regularized |
| `h_θ(x)` | prediction |
| `J(θ)` | mean squared error plus penalty |
| `λ` | regularization strength |
| `J_train`, `J_cv` | errors without the penalty |
| `p` | polynomial degree (8) |
| `μⱼ`, `σⱼ` | training mean, std of feature j |

## 1. Regularized linear regression

Data: change in reservoir water level `x`, water flowing out of dam `y`. Three disjoint sets: training (12) learns `θ`, cross validation (21) selects `λ`, test (21) estimates performance.

Training points are clearly non-linear: low outflow at negative end, sharp rise as level increases.

![Training data: water level versus dam outflow](../../data/regularized_linear_regression/images/ex5_fig_data.png)

### Regularized cost

![Regularized linear regression cost function](../../data/regularized_linear_regression/images/math/eq_cost_reg.png)

First term: fit. Second term: penalty on large `θⱼ`. `θ₀` skipped, shifting prediction up or down should not be penalized. At `θ = [1, 1]`: **303.993**.

### Gradient

Plain derivative for `θ₀`, derivative plus penalty term for the rest:

![Gradient with respect to theta zero](../../data/regularized_linear_regression/images/math/eq_grad_reg_j0.png)

![Gradient with respect to theta j for j at least one](../../data/regularized_linear_regression/images/math/eq_grad_reg_j1.png)

At `θ = [1, 1]`: **[-15.30; 598.250]**. Use to check the implementation.

### Fitting

Minimize `J(θ)` with `fmincg` at `λ = 0`. Two parameters, little room to overfit.

![Linear regression fit with lambda equal to zero](../../data/regularized_linear_regression/images/ex5_fig_linear_fit.png)

Line misses the curve: **high bias** (underfit). More data does not help, a more expressive model does.

## 2. Bias vs. variance

- **High bias:** model too simple. Train and validation errors both high.
- **High variance:** model too flexible. Train error low, validation error much higher.

### Learning curves

Training error, no penalty:

![Training error](../../data/regularized_linear_regression/images/math/eq_train_error.png)

For size `i`: learn `θ` on first `i` examples, train error on those `i`, validation error on whole validation set. Both errors use `λ = 0`; the `λ` passed to `learningCurve` only affects learning `θ`.

![Learning curve for linear regression](../../data/regularized_linear_regression/images/ex5_fig_learning_curve_linear.png)

Both curves high and flat at similar level: high bias.

## 3. Polynomial regression

Map `x → [x, x², …, xᵖ]`, `p = 8`. Still linear in parameters:

![Polynomial hypothesis](../../data/regularized_linear_regression/images/math/eq_poly_hypothesis.png)

Powers get huge (`x = 40` gives `x⁸ ≈ 6.5 × 10¹²`), so normalize each feature with training `μ`, `σ` and prepend ones. Validation and test features use the same training `μ`, `σ`.

At `λ = 0` the fit follows training points, including the drop at the extremes:

![Polynomial fit with lambda equal to zero](../../data/regularized_linear_regression/images/ex5_fig_poly_fit_lambda0.png)

![Polynomial learning curve with lambda equal to zero](../../data/regularized_linear_regression/images/ex5_fig_poly_learning_curve_lambda0.png)

Train error near zero, validation error much higher: **high variance**.

### Adjusting λ

**`λ = 1`.** Follows trend, ignores noise. Train and validation errors low and close: good balance.

![Polynomial fit with lambda equal to one](../../data/regularized_linear_regression/images/ex5_fig_poly_fit_lambda1.png)

![Polynomial learning curve with lambda equal to one](../../data/regularized_linear_regression/images/ex5_fig_poly_learning_curve_lambda1.png)

**`λ = 100`.** Penalty too strong, near-flat curve: high bias again.

![Polynomial fit with lambda equal to one hundred](../../data/regularized_linear_regression/images/ex5_fig_poly_fit_lambda100.png)

### Selecting λ

`validationCurve.m` tries `λ ∈ {0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10}`. Per `λ`: train on full training set, then compute both errors with `λ = 0` so the penalty is not counted twice.

![Validation curve for lambda selection](../../data/regularized_linear_regression/images/ex5_fig_validation_curve.png)

Train error rises with `λ`. Validation error is U-shaped, minimum near **`λ ≈ 3`**. Split is random, so validation error can dip below train error.

### Test error

Test set not used for `θ` or `λ`. At `λ = 3`: **3.8599**.

### Random-subset learning curves (optional)

First-`i` curves depend on data order. Instead, per size `i`: pick `i` random training examples, train, compute both errors, repeat about 50 times, average. Smoother curve. Here the validation error uses the full validation set; the exercise also subsamples it.

![Learning curve with randomly selected examples](../../data/regularized_linear_regression/images/ex5_fig_random_learning_curve.png)

## Reference values

| Quantity | Value |
|---|---|
| cost at `θ = [1, 1]`, `λ = 1` | 303.993 |
| gradient at `θ = [1, 1]`, `λ = 1` | [-15.30; 598.250] |
| best `λ` | about 3 |
| test error at `λ = 3` | 3.8599 |

## Implementation notes

Reference `.m` files map to `regularized_liner_regression.py` (filename typo kept):

- `reg_linreg_cost`: cost and gradient, `θ₀` excluded from penalty.
- `train_linreg`: `scipy.optimize.fmin_cg`.
- `learning_curve`, `learning_curve_random`: first-`i` and 50-subset curves.
- `poly_features`, `normalize_features`: degree-8 map and scaling.
- `validation_curve`: loop over `λ` grid.
- `plot_fit_and_curve`: fit plus learning curve for one `λ`.

`normalize_features` uses `ddof = 0`, Octave `std` uses `ddof = 1`. Test error may differ slightly.
