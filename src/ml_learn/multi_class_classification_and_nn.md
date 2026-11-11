# Multi-class Classification and Neural Networks: Math and Plots

## Symbols

| Symbol | Name | Meaning |
|---|---|---|
| `m` | number of examples | 5000 handwritten digit images |
| `n` | number of features | 400 pixels per image |
| `K` | number of classes | 10 digits |
| `k` | class index | runs from 1 to K |
| `x⁽ⁱ⁾` | input | the 400 pixel intensities of the i-th image, unrolled from the 20 × 20 grid |
| `xⱼ⁽ⁱ⁾` | feature j | intensity of pixel j in example i |
| `x₀` | bias feature | always 1 |
| `y⁽ⁱ⁾` | label | the true digit of example i, from 1 to 10 (the digit 0 is stored as 10) |
| `ŷ` | predicted label | the class the model outputs |
| `θ` | parameters | weights of one logistic regression classifier, length n + 1 |
| `θ⁽ᵏ⁾` | parameters of class k | weights of the classifier that separates class k from the rest |
| `Θ` | parameter matrix | K × (n + 1) matrix whose row k is `θ⁽ᵏ⁾` |
| `θ̃` | unregularized copy | `θ` with the first entry set to 0, so the bias is not penalized |
| `g(z)` | sigmoid | squashes any real number into (0, 1) |
| `h_θ(x)` | hypothesis | predicted probability that `y = 1` for one classifier |
| `h_θ⁽ᵏ⁾(x)` | class-k hypothesis | predicted probability that the image is class k |
| `P(y = k \| x; θ)` | probability | chance of class k given x under parameters θ |
| `J(θ)` | cost | average log loss plus the regularization penalty |
| `∂J/∂θⱼ` | partial derivative | how the cost changes with weight `θⱼ` |
| `∇J(θ)` | gradient | vector of all the partial derivatives |
| `λ` | regularization strength | how strongly large weights are penalized |
| `X` | design matrix | m × (n + 1), one example per row, first column all 1s |
| `y` (vector) | label vector | all m labels stacked |
| `a⁽ˡ⁾` | activations | outputs of layer l for one example |
| `z⁽ˡ⁾` | pre-activations | inputs to layer l's units, before the sigmoid |
| `Θ⁽ˡ⁾` | weight matrix | maps layer l to layer l + 1 |
| `A⁽ˡ⁾` | activation matrix | activations of layer l for all m examples, one per row |
| `h_Θ(x)` | network output | vector of 10 values, one per digit |
| `(h_Θ(x))ₖ` | output unit k | the network's score for digit k |
| `arg max` | index of the maximum | the k with the largest value |
| `Σ` | sum | add up the terms |

## 1. Multi-class classification (one-vs-all)

Data: 5000 handwritten digits, each a 20 × 20 grayscale image unrolled into a 400-dimensional vector. Row i of `X` is `(x⁽ⁱ⁾)ᵀ`, so `X` is 5000 × 400. The labels are `y⁽ⁱ⁾ ∈ {1, …, 10}`, with the digit 0 stored as 10.

![Random examples from the dataset](../../data/ex3/images/ex3_fig_digits.png)

### Logistic regression for one class

**Hypothesis:**

![Hypothesis h(theta) = g(theta transpose x)](../../data/ex3/images/math/eq_hypothesis.png)

**Sigmoid function:**

![Sigmoid function g(z)](../../data/ex3/images/math/eq_sigmoid.png)

**Cost function:**

![Cost function J(theta)](../../data/ex3/images/math/eq_cost.png)

### Vectorizing

One matrix product gives the score `θᵀx⁽ⁱ⁾` of every example at once:

![X theta stacks all the scores](../../data/ex3/images/math/eq_xtheta.png)

**Vectorized cost:**

![Vectorized cost](../../data/ex3/images/math/eq_cost_vec.png)

**Gradient**, one component at a time:

![Gradient component](../../data/ex3/images/math/eq_gradient.png)

**Vectorized gradient**, all components in one expression:

![Vectorized gradient](../../data/ex3/images/math/eq_gradient_vec.png)

### Regularization

Add a penalty on the weights. The sum starts at `j = 1`, so `θ₀` (the bias) is **not** regularized:

![Regularized cost function](../../data/ex3/images/math/eq_cost_reg.png)

**Regularized gradient:**

![Gradient for j = 0](../../data/ex3/images/math/eq_gradient_reg_j0.png)

![Gradient for j >= 1](../../data/ex3/images/math/eq_gradient_reg_j1.png)

**Vectorized**, with `θ̃` equal to `θ` except that its first entry is 0:

![Vectorized regularized gradient](../../data/ex3/images/math/eq_gradient_reg_vec.png)

![Definition of theta tilde](../../data/ex3/images/math/eq_theta_tilde.png)

### One-vs-all

Train one regularized classifier per class. For classifier k, relabel the data so that images of class k get label 1 and all other images get label 0. Classifier k then estimates the probability of its own class:

![Classifier for class k](../../data/ex3/images/math/eq_ova_classifier.png)

Stacking the K parameter vectors as rows gives a single matrix `Θ` of shape `K × (n + 1)`, here 10 × 401.

**Prediction.** Compute every classifier's probability and pick the class with the highest one:

![One-vs-all prediction](../../data/ex3/images/math/eq_ova_prediction.png)

![One-vs-all illustration with three classes](../../data/ex3/images/ex3_fig_one_vs_all.png)

## 2. Neural networks

Logistic regression is a linear classifier. A neural network adds a hidden layer, so it can represent non-linear hypotheses using the same pixel inputs.

**Architecture:** three layers. Each non-output layer also has a bias unit that always outputs +1.

| Layer | Units | Weights to the next layer |
|---|---|---|
| Input | 400 (+ bias) | `Θ⁽¹⁾`: 25 × 401 |
| Hidden | 25 (+ bias) | `Θ⁽²⁾`: 10 × 26 |
| Output | 10 | |

Row j of `Θ⁽ˡ⁾` holds the weights of unit j in the next layer.

![Neural network model](../../data/ex3/images/ex3_fig_network.png)

### Feedforward propagation

For one example, the activations are computed layer by layer. Before each multiplication a bias entry `a₀ = 1` is added to the activation vector:

![Input activation](../../data/ex3/images/math/eq_nn_a1.png)

![Hidden layer input](../../data/ex3/images/math/eq_nn_z2.png)

![Hidden layer activation](../../data/ex3/images/math/eq_nn_a2.png)

![Output layer input](../../data/ex3/images/math/eq_nn_z3.png)

![Output layer activation, the network output](../../data/ex3/images/math/eq_nn_a3.png)

**For all m examples at once**, with one example per row, `A⁽¹⁾` is `X` with a column of ones. A column of ones is prepended to `A⁽²⁾` before the second product:

![Hidden layer, all examples](../../data/ex3/images/math/eq_nn_vec_hidden.png)

![Output layer, all examples](../../data/ex3/images/math/eq_nn_vec_output.png)

### Prediction

As in one-vs-all, the predicted label is the one with the largest output:

![Network prediction](../../data/ex3/images/math/eq_nn_prediction.png)
