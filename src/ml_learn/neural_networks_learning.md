# Neural Networks Learning: Math and Plots

## Symbols

| Symbol | Name | Meaning |
|---|---|---|
| `m` | number of examples | 5000 handwritten digit images |
| `n` | number of input features | 400 pixels per image |
| `K` | number of classes | 10 digits |
| `k` | class index | runs from 1 to K |
| `L` | number of layers | 3: input, hidden, output |
| `l` | layer index | 1, 2, or 3 |
| `s_l` | units in layer l | 400, 25, 10 (bias units not counted) |
| `x⁽ⁱ⁾` | input | the 400 pixel intensities of the i-th image, unrolled from the 20 × 20 grid |
| `xⱼ⁽ⁱ⁾` | feature j | intensity of pixel j in example i |
| `y⁽ⁱ⁾` | label | the true digit of example i, from 1 to 10 (the digit 0 is stored as 10) |
| `y⁽ⁱ⁾` (vector) | target vector | K-dimensional one-hot encoding of the label |
| `y_k⁽ⁱ⁾` | target component | 1 if example i belongs to class k, otherwise 0 |
| `a⁽ˡ⁾` | activations | outputs of layer l for one example |
| `z⁽ˡ⁾` | pre-activations | inputs to layer l's units, before the sigmoid |
| `Θ⁽ˡ⁾` | weight matrix | maps layer l to layer l + 1 |
| `Θ⁽ˡ⁾_{ij}` | weight | weight from unit j in layer l to unit i in layer l + 1 |
| `A⁽ˡ⁾` | activation matrix | activations of layer l for all m examples, one per row |
| `Z⁽ˡ⁾` | pre-activation matrix | pre-activations of layer l for all m examples |
| `h_Θ(x)` | network output | vector of K values, one per class |
| `(h_Θ(x))_k` | output unit k | the network's score for class k |
| `δ⁽ˡ⁾` | error term | how much the units in layer l contribute to the output error |
| `Δ⁽ˡ⁾` | accumulated gradient | sum of `δ⁽ˡ⁺¹⁾(a⁽ˡ⁾)ᵀ` over the examples |
| `D⁽ˡ⁾` | gradient matrix | `∂J/∂Θ⁽ˡ⁾`, after averaging and regularization |
| `J(Θ)` | cost | average log loss plus the regularization penalty |
| `λ` | regularization strength | how strongly large non-bias weights are penalized |
| `g(z)` | sigmoid | squashes any real number into (0, 1) |
| `g′(z)` | sigmoid gradient | `g(z)(1 − g(z))` |
| `ε_init` | initialization range | weights drawn uniformly from `[−ε_init, ε_init]` |
| `L_in`, `L_out` | adjacent layer sizes | units feeding into and out of `Θ⁽ˡ⁾` |
| `θ` | unrolled parameters | all entries of `Θ⁽¹⁾` and `Θ⁽²⁾` stacked in one vector |
| `θ⁽ⁱ⁺⁾`, `θ⁽ⁱ⁻⁾` | perturbed vectors | `θ` with entry i increased or decreased by `ε` |
| `ε` | gradient-check step | small number such as `10⁻⁴` |
| `f_i(θ)` | gradient component | claimed `∂J/∂θ_i` |
| `⊙` | element-wise product | multiply matching entries |
| `arg max` | index of the maximum | the k with the largest value |
| `Σ` | sum | add up the terms |

## 1. The network and its cost

The data are the same 5000 handwritten digits used in the multi-class notes: each example is a 20 × 20 grayscale image unrolled into a 400-dimensional vector. Row i of `X` is `(x⁽ⁱ⁾)ᵀ`, so `X` is 5000 × 400, and the labels are `y⁽ⁱ⁾ ∈ {1, …, 10}`, with the digit 0 stored as 10. The exercise files are `ex4data1.mat` and `ex4weights.mat`; this repository stores the same arrays as `data/ex3/ex3data1.mat` and `data/ex3/ex3weights.mat`.

![Random examples from the dataset](../../data/ex4/images/ex4_fig_digits.png)

### Architecture

The network has three layers. Each non-output layer has a bias unit that always outputs +1.

| Layer | Units | Weights to the next layer |
|---|---|---|
| Input | 400 (+ bias) | `Θ⁽¹⁾`: 25 × 401 |
| Hidden | 25 (+ bias) | `Θ⁽²⁾`: 10 × 26 |
| Output | 10 | |

Row i of `Θ⁽ˡ⁾` holds the weights of unit i in layer l + 1, and column j is the weight attached to unit j in layer l (column 0 is the bias unit). The pretrained weights `Θ⁽¹⁾` and `Θ⁽²⁾` are stored in `ex4weights.mat` (`data/ex3/ex3weights.mat` in this repository).

![Neural network model](../../data/ex4/images/ex4_fig_network.png)

### Feedforward propagation

For one example, the activations are computed layer by layer. Before each multiplication a bias entry `a₀ = 1` is added to the activation vector:

![Input activation](../../data/ex4/images/math/eq_ff_a1.png)

![Bias units](../../data/ex4/images/math/eq_ff_bias.png)

![Hidden layer input](../../data/ex4/images/math/eq_ff_z2.png)

![Hidden layer activation](../../data/ex4/images/math/eq_ff_a2.png)

![Output layer input](../../data/ex4/images/math/eq_ff_z3.png)

![Output layer activation, the network output](../../data/ex4/images/math/eq_ff_a3.png)

**For all m examples at once**, with one example per row, `A⁽¹⁾` is `X` with a column of ones. A column of ones is prepended to `A⁽²⁾` before the second product:

![Hidden layer, all examples](../../data/ex4/images/math/eq_ff_vec_z2.png)

![Output layer, all examples](../../data/ex4/images/math/eq_ff_vec_z3.png)

### Recoding the labels

The output layer has one unit per class, so each label is recoded as a K-dimensional one-hot vector. If `x⁽ⁱ⁾` is an image of the digit 5, then `y⁽ⁱ⁾` has `y₅ = 1` and all other entries equal to 0:

![One-hot label vector](../../data/ex4/images/math/eq_one_hot.png)

### Unregularized cost

The cost sums the log loss over all m examples and all K output units. The k-th output of the network is the activation of the k-th output unit, `(h_Θ(x⁽ⁱ⁾))_k = a_k⁽³⁾`:

![Cost function J(Theta)](../../data/ex4/images/math/eq_cost.png)

Here `K = 10` is the number of possible labels. At the pretrained parameters with `λ = 0`, this cost is about **0.287629**.

### Regularized cost

Add a penalty on the weights. The bias weights, which form the first column of each `Θ`, are **not** regularized:

![Regularized cost function](../../data/ex4/images/math/eq_cost_reg.png)

With `s_l` units in layer l, the penalty generalizes to:

![General regularized cost](../../data/ex4/images/math/eq_cost_reg_general.png)

At the pretrained parameters with `λ = 1`, the cost is about **0.383770**.

### Reference values

| Quantity | Value |
|---|---|
| `m` | 5000 |
| input units | 400 |
| hidden units | 25 |
| output units | 10 |
| `Θ⁽¹⁾` | 25 × 401 |
| `Θ⁽²⁾` | 10 × 26 |
| unrolled parameters | 10,285 |
| cost at pretrained `Θ`, `λ = 0` | 0.287629 |
| cost at pretrained `Θ`, `λ = 1` | 0.383770 |
| training accuracy after learning | about 95.3% |

## 2. Backpropagation

To minimize `J(Θ)` we need its gradient. Backpropagation computes it efficiently: a forward pass produces the activations, then the error at the output is propagated backward through the layers. For each unit j in layer l, the error term `δ_j⁽ˡ⁾` measures how much that unit was responsible for the output error.

![Backpropagation updates](../../data/ex4/images/ex4_fig_backprop.png)

### Sigmoid gradient

The sigmoid and its derivative are:

![Sigmoid function g(z)](../../data/ex4/images/math/eq_sigmoid.png)

![Sigmoid gradient g prime of z](../../data/ex4/images/math/eq_sigmoid_gradient.png)

The derivative is largest at `z = 0`, where `g′(0) = 0.25`, and is close to 0 for large positive or negative z. It is applied element-wise to vectors and matrices.

### Random initialization

If all weights start equal, every hidden unit computes the same feature and the network cannot break symmetry. Initialize each `Θ⁽ˡ⁾` with small random values:

![Initialization range](../../data/ex4/images/math/eq_epsilon_init.png)

![Random initialization](../../data/ex4/images/math/eq_rand_init.png)

A good choice is `ε_init = √6 / √(L_in + L_out)`, about 0.12 for both layers here. The PDF uses `ε_init = 0.12`.

### The algorithm

Backpropagation processes one example `(x⁽ᵗ⁾, y⁽ᵗ⁾)` at a time.

**1. Forward pass.** Set `a⁽¹⁾ = x⁽ᵗ⁾`, add the bias, and compute the activations of the hidden and output layers:

![Input activation](../../data/ex4/images/math/eq_ff_a1.png)

![Bias units](../../data/ex4/images/math/eq_ff_bias.png)

![Hidden layer input](../../data/ex4/images/math/eq_ff_z2.png)

![Hidden layer activation](../../data/ex4/images/math/eq_ff_a2.png)

![Output layer input](../../data/ex4/images/math/eq_ff_z3.png)

![Output layer activation](../../data/ex4/images/math/eq_ff_a3.png)

**2. Output error.** For each output unit k, the error is the difference between the network's activation and the target value:

![Output error](../../data/ex4/images/math/eq_bp_delta3.png)

**3. Hidden error.** The hidden layer has no target, so its error is a weighted average of the output errors, scaled by the slope of the sigmoid:

![Hidden error](../../data/ex4/images/math/eq_bp_delta2.png)

The bias unit has no error: remove `δ₀⁽²⁾` before continuing.

**4. Accumulate the gradient.** Add this example's contribution to the running sum:

![Accumulate the gradient](../../data/ex4/images/math/eq_bp_accumulate.png)

**5. Average.** After all m examples, divide by m to obtain the unregularized gradient:

![Average the accumulated gradient](../../data/ex4/images/math/eq_bp_divide.png)

### Vectorized backpropagation

For all m examples at once, let `A⁽¹⁾` be `X` with a bias column, `A⁽²⁾` the hidden activations with a bias column, and `Y` the m × K matrix of one-hot labels. The output error is:

![Vectorized output error](../../data/ex4/images/math/eq_bp_vec_delta3.png)

The hidden error removes the bias column before the element-wise product:

![Vectorized hidden error](../../data/ex4/images/math/eq_bp_vec_delta2.png)

The accumulated gradients and their averages are:

![Gradient for layer 1](../../data/ex4/images/math/eq_bp_vec_D1.png)

![Gradient for layer 2](../../data/ex4/images/math/eq_bp_vec_D2.png)

With these shapes, `δ⁽²⁾` is m × 25 and `A⁽¹⁾` is m × 401, so `Δ⁽¹⁾` is 25 × 401. Likewise `δ⁽³⁾` is m × 10 and `A⁽²⁾` is m × 26, so `Δ⁽²⁾` is 10 × 26.

### Gradient checking

Backpropagation can be wrong in ways that still produce a decreasing cost, so check it numerically. First unroll all parameters into one long vector:

![Unrolled parameters](../../data/ex4/images/math/eq_unroll.png)

For each component i, perturb only that component:

![Perturbed vector, plus epsilon](../../data/ex4/images/math/eq_grad_check_plus.png)

![Perturbed vector, minus epsilon](../../data/ex4/images/math/eq_grad_check_minus.png)

Compare the analytic derivative with the central difference:

![Numerical gradient](../../data/ex4/images/math/eq_grad_check.png)

The two should agree to at least four significant digits for `ε = 10⁻⁴`. A convenient scalar summary is the relative difference:

![Relative difference](../../data/ex4/images/math/eq_rel_diff.png)

If backpropagation is correct, the relative difference is below about `10⁻⁹` on a small network. Turn gradient checking off before training, because each component needs two full cost evaluations.

### Regularized gradient

After backpropagation, add the regularization term to every non-bias weight. The bias column `j = 0` is left unchanged:

![Gradient for j = 0](../../data/ex4/images/math/eq_grad_reg_j0.png)

![Gradient for j >= 1](../../data/ex4/images/math/eq_grad_reg_j1.png)

In code, this is the same as adding `λ/m · Θ⁽ˡ⁾[:, 1:]` to the gradient columns after dividing by m.

## 3. Learning and inspecting the network

### Learning the parameters

With the cost and gradient in hand, minimize the cost over the unrolled parameters:

![Minimize J(Theta)](../../data/ex4/images/math/eq_j_min.png)

The PDF uses `fmincg`; the Python implementation uses `scipy.optimize.minimize` with the conjugate-gradient method. The optimizer needs the cost and gradient together. With `λ = 1` and the default number of iterations, the training accuracy is about **95.3%**. More iterations and a tuned `λ` can fit the training set almost perfectly.

### Prediction and accuracy

A prediction is a forward pass followed by choosing the output unit with the largest value:

![Network prediction](../../data/ex4/images/math/eq_prediction.png)

Because the labels are stored as 1 to 10, add 1 to the zero-based index returned by `argmax`. The training accuracy is the fraction of examples whose predicted label matches the true label:

![Training accuracy](../../data/ex4/images/math/eq_accuracy.png)

### Visualizing the hidden layer

The i-th row of `Θ⁽¹⁾`, with the bias entry removed, is a 400-dimensional weight vector. Reshaping it to 20 × 20 shows the pattern that hidden unit i responds to:

![Hidden unit visualization](../../data/ex4/images/math/eq_hidden_visualization.png)

![Visualization of the hidden units](../../data/ex4/images/ex4_fig_hidden_units.png)

The units roughly detect strokes and other local patterns in the input.

### Optional: regularization and overfitting

A neural network with many hidden units is very expressive. With a small `λ` and a large `MaxIter`, it can fit the training set almost perfectly and overfit. Increasing `λ` penalizes large weights and smooths the learned representation; changing `λ` and `MaxIter` also changes the hidden-unit visualizations. The optional part of the exercise explores this trade-off.
