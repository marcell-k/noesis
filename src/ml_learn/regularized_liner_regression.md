# Regularized Linear Regression and Bias vs. Variance: Math and Plots

## Symbols

| Symbol | Name | Meaning |
|---|---|---|
| `m` | number of training examples | 12 historical records of water level and dam outflow |
| `n` | number of features | 1, the change in water level |
| `x⁽ⁱ⁾` | input | change in water level for the i-th record |
| `y⁽ⁱ⁾` | target | water flowing out of the dam for the i-th record |
| `X`, `y` | training set | the examples the model learns from |
| `Xval`, `yval` | cross validation set | 21 examples used to choose `λ` |
| `Xtest`, `ytest` | test set | 21 unseen examples used for the final estimate |
| `θ` | parameters | the vector of weights, `[θ₀, θ₁]` for linear regression |
| `θ₀` | intercept | the term that is **not** regularized |
| `θⱼ` | weight j | coefficient of feature j |
| `h_θ(x)` | hypothesis | the model's prediction for input x |
| `J(θ)` | cost | mean squared error plus the regularization penalty |
| `λ` | regularization strength | how strongly large non-bias weights are penalized |
| `J_train(θ)` | training error | mean squared error on the training examples, without the penalty |
| `J_cv(θ)` | cross validation error | mean squared error on the validation set, without the penalty |
| `p` | polynomial degree | 8 in the polynomial regression part |
| `xⱼ` | mapped feature | `xʲ`, the j-th power of the original feature |
| `μⱼ`, `σⱼ` | mean, standard deviation | training statistics used to normalize feature j |
| `i` | training set size | the first i examples are used to fit the model |
| `fmincg` | optimizer | Octave/MATLAB's conjugate-gradient minimizer |

## 1. Regularized linear regression

The data record the change in water level `x` in a reservoir and the amount of water `y` flowing out of a dam. The examples are split into three disjoint parts:

| Set | Examples | Purpose |
|---|---|---|
| Training | 12 | learn the parameters `θ` |
| Cross validation | 21 | select the regularization parameter `λ` |
| Test | 21 | estimate performance on unseen data |

The training points follow a clear non-linear pattern: the outflow is low at the negative end of the water-level range and rises sharply as the water level increases.

![Training data: water level versus dam outflow](../../data/ex5/images/ex5_fig_data.png)

### Regularized cost

The cost is the usual mean squared error plus a penalty on the size of the weights:

![Regularized linear regression cost function](../../data/ex5/images/math/eq_cost_reg.png)

The first term measures how well the hypothesis fits the data. The second term penalizes large `θⱼ`, which keeps the model from fitting noise. The intercept `θ₀` is deliberately left out of the penalty: shifting the prediction up or down should not be discouraged. With `θ = [1, 1]` the cost is **303.993**.

### Gradient

The partial derivatives follow the same pattern: the unregularized derivative for `θ₀`, and the derivative plus a penalty term for every other `θⱼ`.

![Gradient with respect to theta zero](../../data/ex5/images/math/eq_grad_reg_j0.png)

![Gradient with respect to theta j for j at least one](../../data/ex5/images/math/eq_grad_reg_j1.png)

At `θ = [1, 1]` the gradient is **[-15.30; 598.250]**. These values are useful for checking an implementation before training.

### Fitting the model

`trainLinearReg.m` minimizes `J(θ)` with `fmincg`. For this first fit the regularization parameter is set to `λ = 0`, because a two-parameter linear model has little room to overfit. The fitted line is the best straight-line approximation to the data:

![Linear regression fit with lambda equal to zero](../../data/ex5/images/ex5_fig_linear_fit.png)

The line misses the curved pattern: it underfits. In bias-variance terms, this is a **high-bias** model. It is too simple for the data, and adding more training examples would not fix the problem. The cure is a more expressive model, not more data.

## 2. Bias vs. variance

Two failure modes dominate supervised learning:

- **High bias (underfitting):** the model is too simple. Both training and validation errors are high.
- **High variance (overfitting):** the model is too flexible. Training error is low, but validation error is much higher.

A learning curve makes the distinction visible by plotting training and validation error as a function of the training set size.

### Learning curves

The training error for a data set is the mean squared error without the regularization term:

![Training error](../../data/ex5/images/math/eq_train_error.png)

To build the curve, the model is trained `m` times. For training set size `i`, only the first `i` examples are used to learn `θ`. The training error is then computed on those same `i` examples, and the validation error is computed on the entire cross validation set. Both errors are evaluated with `λ = 0`; the `λ` passed to `learningCurve` only affects how `θ` is learned.

![Learning curve for linear regression](../../data/ex5/images/ex5_fig_learning_curve_linear.png)

Both curves are high and flatten out at a similar level. That is the signature of high bias: the model is already too simple, so more examples do not close the gap. A high-variance model would instead show a low training error and a validation error that stays well above it.

## 3. Polynomial regression

The linear model cannot capture the curve, so the feature is expanded into powers of the water level:

`x → [x, x², x³, …, xᵖ]`, with `p = 8`. The hypothesis is still linear in the parameters, only the features have changed:

![Polynomial hypothesis](../../data/ex5/images/math/eq_poly_hypothesis.png)

Higher powers can be enormous: for `x = 40`, the feature `x⁸` is about `6.5 × 10¹²`. Before training, each polynomial feature is normalized with the training mean and standard deviation, and a column of ones is prepended for the intercept. The validation and test features are normalized with the same `μ` and `σ` computed from the training set.

With `λ = 0`, the degree-8 polynomial follows the training points very closely, including the sharp drop at the extremes:

![Polynomial fit with lambda equal to zero](../../data/ex5/images/ex5_fig_poly_fit_lambda0.png)

The corresponding learning curve shows the opposite problem from the linear model:

![Polynomial learning curve with lambda equal to zero](../../data/ex5/images/ex5_fig_poly_learning_curve_lambda0.png)

The training error is almost zero, while the validation error remains much higher. The gap is the signature of **high variance**: the model has memorized the training set and does not generalize. The polynomial wiggles and drops off at the edges where there are no training points to constrain it.

### Adjusting the regularization parameter

Regularization controls the trade-off. The `λ` value is varied while keeping the degree-8 feature mapping fixed.

**`λ = 1`.** The fit follows the overall trend without chasing every point:

![Polynomial fit with lambda equal to one](../../data/ex5/images/ex5_fig_poly_fit_lambda1.png)

The learning curve shows training and validation errors that are both low and close to each other:

![Polynomial learning curve with lambda equal to one](../../data/ex5/images/ex5_fig_poly_learning_curve_lambda1.png)

This is a good bias-variance balance.

**`λ = 100`.** The penalty is now too strong. The model is pushed toward small weights and produces an almost flat curve:

![Polynomial fit with lambda equal to one hundred](../../data/ex5/images/ex5_fig_poly_fit_lambda100.png)

This is high bias again: the model is prevented from following the data. Regularization is useful only in the right amount.

### Selecting λ with a cross validation set

Rather than trying values by hand, `validationCurve.m` evaluates a grid of candidates:

`λ ∈ {0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10}`.

For each `λ`, the model is trained on the full training set, then the training and validation errors are computed with `λ = 0` so that the penalty is not counted twice. The resulting curves are:

![Validation curve for lambda selection](../../data/ex5/images/ex5_fig_validation_curve.png)

As `λ` grows, the training error rises because the model is more constrained. The validation error is U-shaped: it falls while regularization reduces variance, reaches a minimum, then rises as regularization introduces too much bias. The minimum is around **`λ ≈ 3`**, so that is the value chosen for the final model. Because the data split is random, the validation error can occasionally be slightly lower than the training error.

### Test error

Once `λ` has been selected on the validation set, the test set gives an unbiased estimate of performance. With `λ = 3`, the test error is **3.8599**. The test set was not used to learn `θ` or to choose `λ`, so this number reflects how the model might perform on new data.

### Learning curves with random subsets (optional)

Using the first `i` examples every time can make a learning curve depend on the ordering of the data. A more stable estimate averages over many random subsets:

1. Choose `i` examples at random from the training set and `i` from the validation set.
2. Train on the chosen training subset and compute both errors.
3. Repeat about 50 times and average the errors.

The averaged curve is smoother and less sensitive to which examples happen to come first. For `λ = 0.01` the result is:

![Learning curve with randomly selected examples](../../data/ex5/images/ex5_fig_random_learning_curve.png)

## Reference values

| Quantity | Value |
|---|---|
| training examples `m` | 12 |
| validation examples | 21 |
| test examples | 21 |
| polynomial degree `p` | 8 |
| cost at `θ = [1, 1]`, `λ = 1` | 303.993 |
| gradient at `θ = [1, 1]`, `λ = 1` | [-15.30; 598.250] |
| best `λ` from cross validation | about 3 |
| test error at `λ = 3` | 3.8599 |
| `λ` grid | 0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10 |

## Implementation notes

The reference exercise uses `linearRegCostFunction.m` for the cost and gradient, `learningCurve.m` for the learning curves, `polyFeatures.m` for the power mapping, and `validationCurve.m` for the `λ` search. In this repository, `regularized_liner_regression.py` implements the same steps in Python with NumPy and SciPy:

- `reg_linreg_cost` returns both `J` and the gradient, with the first entry excluded from the penalty.
- `train_linreg` minimizes the cost with `scipy.optimize.fmin_cg`.
- `learning_curve` retrains on the first `i` examples and evaluates both errors with `λ = 0`.
- `poly_features` and `normalize_features` build and scale the degree-8 features.
- `validation_curve` loops over the `λ` grid and returns the training and validation errors.
- `learning_curve_random` averages the errors over 50 random subsets.
