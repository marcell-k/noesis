# Neural Networks Learning: Math and Plots

## Symbols

| Symbol | Meaning |
|---|---|
| `m`, `n`, `K` | examples (5000), inputs (400 pixels), classes (10) |
| `L`, `s_l` | layers (3); units in layer l, bias not counted (400, 25, 10) |
| `x⁽ⁱ⁾`, `y⁽ⁱ⁾` | pixels of image i; its digit, 1 to 10 (digit 0 stored as 10) |
| `y⁽ⁱ⁾` (vector) | one-hot encoding of the label, K entries |
| `a⁽ˡ⁾`, `z⁽ˡ⁾` | activations and pre-activations (before sigmoid) of layer l |
| `A⁽ˡ⁾`, `Z⁽ˡ⁾` | the same for all m examples, one per row |
| `Θ⁽ˡ⁾` | weights from layer l to l + 1; `Θ⁽ˡ⁾_{ij}`: unit j to unit i |
| `h_Θ(x)` | network output, K values |
| `δ⁽ˡ⁾` | error term of layer l |
| `Δ⁽ˡ⁾`, `D⁽ˡ⁾` | accumulated gradient; averaged and regularized gradient `∂J/∂Θ⁽ˡ⁾` |
| `J(Θ)` | average log loss plus regularization penalty |
| `λ` | regularization strength |
| `g(z)`, `g′(z)` | sigmoid; its slope `g(z)(1 − g(z))` |
| `ε_init` | initialization range, weights uniform in `[−ε_init, ε_init]` |
| `θ`, `ε` | all weights unrolled into one vector; gradient-check step (`10⁻⁴`) |
| `⊙` | element-wise product |

## 1. The network and its cost

Same 5000 digits as the multi-class notes: 20 × 20 image unrolled into 400 values, `X` is 5000 × 400, labels 1 to 10. Exercise files are `ex4data1.mat` and `ex4weights.mat`. This repo stores the same arrays as `data/multi_class_classification/digits.npz` and `data/multi_class_classification/nn_weights.npz`.

![Random examples from the dataset](../../data/neural_networks_learning/images/ex4_fig_digits.png)

### Architecture

Three layers. Each non-output layer has a bias unit that outputs +1.

| Layer | Units | Weights to next layer |
|---|---|---|
| Input | 400 (+ bias) | `Θ⁽¹⁾`: 25 × 401 |
| Hidden | 25 (+ bias) | `Θ⁽²⁾`: 10 × 26 |
| Output | 10 | |

Row i of `Θ⁽ˡ⁾` holds weights of unit i in layer l + 1. Column 0 is the bias.

![Neural network model](../../data/neural_networks_learning/images/ex4_fig_network.png)

### Feedforward propagation

Add bias entry `a₀ = 1` before each multiplication:

![Input activation](../../data/neural_networks_learning/images/math/eq_ff_a1.png)

![Bias units](../../data/neural_networks_learning/images/math/eq_ff_bias.png)

![Hidden layer input](../../data/neural_networks_learning/images/math/eq_ff_z2.png)

![Hidden layer activation](../../data/neural_networks_learning/images/math/eq_ff_a2.png)

![Output layer input](../../data/neural_networks_learning/images/math/eq_ff_z3.png)

![Output layer activation, the network output](../../data/neural_networks_learning/images/math/eq_ff_a3.png)

All m examples at once, one per row; prepend a column of ones to `A⁽¹⁾` and `A⁽²⁾`:

![Hidden layer, all examples](../../data/neural_networks_learning/images/math/eq_ff_vec_z2.png)

![Output layer, all examples](../../data/neural_networks_learning/images/math/eq_ff_vec_z3.png)

### Recoding the labels

One output unit per class, so each label becomes a one-hot vector. Digit 5 gives `y₅ = 1`, all others 0:

![One-hot label vector](../../data/neural_networks_learning/images/math/eq_one_hot.png)

### Cost

Log loss summed over all m examples and K outputs, where `(h_Θ(x⁽ⁱ⁾))_k = a_k⁽³⁾`:

![Cost function J(Theta)](../../data/neural_networks_learning/images/math/eq_cost.png)

Regularized cost. Bias weights (first column of each `Θ`) are **not** penalized:

![Regularized cost function](../../data/neural_networks_learning/images/math/eq_cost_reg.png)

General form:

![General regularized cost](../../data/neural_networks_learning/images/math/eq_cost_reg_general.png)

### Reference values

| Quantity | Value |
|---|---|
| unrolled parameters | 10,285 (25 × 401 + 10 × 26) |
| cost at pretrained `Θ`, `λ = 0` | 0.287629 |
| cost at pretrained `Θ`, `λ = 1` | 0.383770 |
| training accuracy after learning | about 95.3% at 50 iterations, `λ = 1` (PDF) |

The code runs 400 iterations, so its accuracy is higher and varies with the random init.

## 2. Backpropagation

Backpropagation computes the gradient of `J(Θ)`: forward pass, then push the output error backward. `δ_j⁽ˡ⁾` measures how much unit j in layer l caused the output error.

![Backpropagation updates](../../data/neural_networks_learning/images/ex4_fig_backprop.png)

### Sigmoid gradient

![Sigmoid function g(z)](../../data/neural_networks_learning/images/math/eq_sigmoid.png)

![Sigmoid gradient g prime of z](../../data/neural_networks_learning/images/math/eq_sigmoid_gradient.png)

Largest at `z = 0`, where `g′(0) = 0.25`. Near 0 for large `|z|`. Applied element-wise.

### Random initialization

Equal starting weights make every hidden unit compute the same feature. Break symmetry with small random values:

![Initialization range](../../data/neural_networks_learning/images/math/eq_epsilon_init.png)

![Random initialization](../../data/neural_networks_learning/images/math/eq_rand_init.png)

Rule of thumb gives `ε_init ≈ 0.12` for `Θ⁽¹⁾` (400 → 25) but `≈ 0.41` for `Θ⁽²⁾` (25 → 10). The exercise uses 0.12 for both.

### The algorithm

For each example `(x⁽ᵗ⁾, y⁽ᵗ⁾)`:

**1. Forward pass.** Same equations as in section 1, with `a⁽¹⁾ = x⁽ᵗ⁾`.

**2. Output error:**

![Output error](../../data/neural_networks_learning/images/math/eq_bp_delta3.png)

**3. Hidden error.** No target here, so weight the output errors and scale by the sigmoid slope:

![Hidden error](../../data/neural_networks_learning/images/math/eq_bp_delta2.png)

Drop `δ₀⁽²⁾`, bias has no error.

**4. Accumulate:**

![Accumulate the gradient](../../data/neural_networks_learning/images/math/eq_bp_accumulate.png)

**5. Average** over all m examples:

![Average the accumulated gradient](../../data/neural_networks_learning/images/math/eq_bp_divide.png)

### Vectorized

With `Y` the m × K one-hot matrix:

![Vectorized output error](../../data/neural_networks_learning/images/math/eq_bp_vec_delta3.png)

Remove the bias column before the element-wise product:

![Vectorized hidden error](../../data/neural_networks_learning/images/math/eq_bp_vec_delta2.png)

![Gradient for layer 1](../../data/neural_networks_learning/images/math/eq_bp_vec_D1.png)

![Gradient for layer 2](../../data/neural_networks_learning/images/math/eq_bp_vec_D2.png)

Shapes: `δ⁽²⁾` m × 25, `A⁽¹⁾` m × 401, so `Δ⁽¹⁾` 25 × 401. `δ⁽³⁾` m × 10, `A⁽²⁾` m × 26, so `Δ⁽²⁾` 10 × 26.

### Regularized gradient

Add the penalty to non-bias weights only. Column `j = 0` is unchanged:

![Gradient for j = 0](../../data/neural_networks_learning/images/math/eq_grad_reg_j0.png)

![Gradient for j >= 1](../../data/neural_networks_learning/images/math/eq_grad_reg_j1.png)

Code: add `λ/m · Θ⁽ˡ⁾[:, 1:]` to the gradient columns after dividing by m.

### Gradient checking

Backprop bugs can still give a falling cost, so check numerically. Unroll all weights:

![Unrolled parameters](../../data/neural_networks_learning/images/math/eq_unroll.png)

Perturb one component at a time:

![Perturbed vector, plus epsilon](../../data/neural_networks_learning/images/math/eq_grad_check_plus.png)

![Perturbed vector, minus epsilon](../../data/neural_networks_learning/images/math/eq_grad_check_minus.png)

![Numerical gradient](../../data/neural_networks_learning/images/math/eq_grad_check.png)

Agree to 4+ digits at `ε = 10⁻⁴`. Scalar summary:

![Relative difference](../../data/neural_networks_learning/images/math/eq_rel_diff.png)

Below about `10⁻⁹` on a small network means backprop is right. Turn checking off before training, two full cost evaluations per component.

## 3. Learning and inspecting the network

### Learning

![Minimize J(Theta)](../../data/neural_networks_learning/images/math/eq_j_min.png)

The PDF uses `fmincg`. Python uses `scipy.optimize.minimize` with method `CG` and `jac=True`, so cost and gradient come from one call. More iterations and tuned `λ` can fit the training set almost perfectly.

### Prediction and accuracy

Forward pass, then largest output. Add 1 to the zero-based `argmax` index, labels run 1 to 10:

![Network prediction](../../data/neural_networks_learning/images/math/eq_prediction.png)

![Training accuracy](../../data/neural_networks_learning/images/math/eq_accuracy.png)

### Visualizing the hidden layer

Row i of `Θ⁽¹⁾` without bias is 400 weights. Reshape to 20 × 20 to see what hidden unit i responds to:

![Hidden unit visualization](../../data/neural_networks_learning/images/math/eq_hidden_visualization.png)

![Visualization of the hidden units](../../data/neural_networks_learning/images/ex4_fig_hidden_units.png)

Units roughly detect strokes and local patterns.

### Optional: overfitting

Small `λ` with large `MaxIter` fits training data almost perfectly and overfits. Larger `λ` penalizes big weights and smooths the hidden-unit images.
