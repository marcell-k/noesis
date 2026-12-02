# Multi-class Classification and Neural Networks: Math and Plots

## Symbols

| Symbol | Meaning |
|---|---|
| `m`, `n`, `K` | examples (5000), features (400 pixels), classes (10 digits) |
| `x⁽ⁱ⁾`, `y⁽ⁱ⁾` | pixels of image i; its digit, 1 to 10 (digit 0 stored as 10) |
| `θ`, `θ⁽ᵏ⁾` | weights of one classifier; of the classifier for class k |
| `Θ` | K × (n + 1) matrix, row k is `θ⁽ᵏ⁾` (one-vs-all); or layer weights `Θ⁽ˡ⁾` (network) |
| `θ̃` | `θ` with first entry 0, so bias is not penalized |
| `g(z)` | sigmoid, squashes any real number into (0, 1) |
| `h_θ(x)` | predicted probability that `y = 1` |
| `J(θ)` | average log loss plus regularization penalty |
| `λ` | regularization strength |
| `X` | m × (n + 1), one example per row, first column all 1s |
| `a⁽ˡ⁾`, `z⁽ˡ⁾` | activations and pre-activations of layer l |
| `A⁽ˡ⁾` | activations of layer l for all m examples, one per row |
| `h_Θ(x)` | network output, 10 values, one per digit |

## 1. Multi-class classification (one-vs-all)

Data: 5000 handwritten digits, each a 20 × 20 grayscale image unrolled into 400 values. `X` is 5000 × 400. Labels are 1 to 10, with the digit 0 stored as 10. Part 1 of the code remaps 10 to 0; part 2 keeps 1 to 10 because the pretrained network expects it.

![Random examples from the dataset](../../data/multi_class_classification/images/ex3_fig_digits.png)

### Logistic regression for one class

**Hypothesis:**

![Hypothesis h(theta) = g(theta transpose x)](../../data/multi_class_classification/images/math/eq_hypothesis.png)

**Sigmoid:**

![Sigmoid function g(z)](../../data/multi_class_classification/images/math/eq_sigmoid.png)

**Cost:**

![Cost function J(theta)](../../data/multi_class_classification/images/math/eq_cost.png)

### Vectorizing

One matrix product scores every example:

![X theta stacks all the scores](../../data/multi_class_classification/images/math/eq_xtheta.png)

![Vectorized cost](../../data/multi_class_classification/images/math/eq_cost_vec.png)

Gradient, per component and vectorized:

![Gradient component](../../data/multi_class_classification/images/math/eq_gradient.png)

![Vectorized gradient](../../data/multi_class_classification/images/math/eq_gradient_vec.png)

### Regularization

The penalty sum starts at `j = 1`, so `θ₀` (bias) is **not** regularized:

![Regularized cost function](../../data/multi_class_classification/images/math/eq_cost_reg.png)

![Gradient for j = 0](../../data/multi_class_classification/images/math/eq_gradient_reg_j0.png)

![Gradient for j >= 1](../../data/multi_class_classification/images/math/eq_gradient_reg_j1.png)

Vectorized, with `θ̃` equal to `θ` except first entry 0:

![Vectorized regularized gradient](../../data/multi_class_classification/images/math/eq_gradient_reg_vec.png)

![Definition of theta tilde](../../data/multi_class_classification/images/math/eq_theta_tilde.png)

### One-vs-all

Train one regularized classifier per class. For class k, relabel images of class k as 1 and all others as 0:

![Classifier for class k](../../data/multi_class_classification/images/math/eq_ova_classifier.png)

Stack the K vectors as rows into `Θ`, 10 × 401. Predict the class with the highest probability:

![One-vs-all prediction](../../data/multi_class_classification/images/math/eq_ova_prediction.png)

![One-vs-all illustration with three classes](../../data/multi_class_classification/images/ex3_fig_one_vs_all.png)

## 2. Neural networks

Logistic regression is linear. A hidden layer lets the model represent non-linear hypotheses from the same pixels. Here the weights are pretrained, only the forward pass is needed.

Three layers. Each non-output layer has a bias unit that outputs +1.

| Layer | Units | Weights to next layer |
|---|---|---|
| Input | 400 (+ bias) | `Θ⁽¹⁾`: 25 × 401 |
| Hidden | 25 (+ bias) | `Θ⁽²⁾`: 10 × 26 |
| Output | 10 | |

Row j of `Θ⁽ˡ⁾` holds the weights of unit j in the next layer.

![Neural network model](../../data/multi_class_classification/images/ex3_fig_network.png)

### Feedforward propagation

Add bias entry `a₀ = 1` before each multiplication:

![Input activation](../../data/multi_class_classification/images/math/eq_nn_a1.png)

![Hidden layer input](../../data/multi_class_classification/images/math/eq_nn_z2.png)

![Hidden layer activation](../../data/multi_class_classification/images/math/eq_nn_a2.png)

![Output layer input](../../data/multi_class_classification/images/math/eq_nn_z3.png)

![Output layer activation, the network output](../../data/multi_class_classification/images/math/eq_nn_a3.png)

All m examples at once, one per row; prepend a column of ones to `A⁽¹⁾` and `A⁽²⁾`:

![Hidden layer, all examples](../../data/multi_class_classification/images/math/eq_nn_vec_hidden.png)

![Output layer, all examples](../../data/multi_class_classification/images/math/eq_nn_vec_output.png)

### Prediction

Pick the largest output. Add 1 to the zero-based `argmax` index, labels run 1 to 10:

![Network prediction](../../data/multi_class_classification/images/math/eq_nn_prediction.png)
