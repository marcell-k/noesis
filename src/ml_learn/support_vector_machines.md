# Support Vector Machines: Math and Plots

## Symbols

| Symbol | Meaning |
|---|---|
| `m`, `n` | examples (51, 863, 211 in 2-D sets; 4000 spam), features (2; 1899 spam) |
| `x⁽ⁱ⁾`, `y⁽ⁱ⁾` | feature vector; label (1 positive/spam, 0 negative) |
| `ŷ` | predicted label |
| `C` | misclassification penalty; large `C` fits every training point |
| `σ` | Gaussian bandwidth, how fast similarity falls with distance |
| `K_gaussian` | Gaussian kernel, similarity of two examples |
| `γ` | scikit-learn width, `1 / (2σ²)` |
| `λ` | regularization strength, `C` acts like `1/λ` |
| `Xval`, `yval` | validation set (200), picks `C` and `σ` for dataset 3 |
| `𝟙` | indicator, 1 if condition true else 0 |
| `vocabList` | the 1899 spam-classifier words |
| `wordIndices` | vocabulary positions of words found in an email |

## 1. Linear SVM and the C parameter

Data: 51 two-dimensional examples, positives `+`, negatives `o`. Almost linearly separable, except one positive outlier near `(0.1, 4.1)`.

![Example Dataset 1](../../data/support_vector_machines/images/ex6_fig_data1.png)

SVM finds the largest-margin boundary. `C` trades margin width against training errors:

- **Small `C`:** errors cheap, wide margin, some points ignored.
- **Large `C`:** errors costly, boundary bends to classify every point.

`C` behaves like inverse regularization:

![C is similar to 1 over lambda](../../data/support_vector_machines/images/math/eq_c_lambda.png)

`C = 1`: boundary sits in the natural gap, ignores the outlier.

![SVM decision boundary with C = 1](../../data/support_vector_machines/images/ex6_fig_boundary_linear_c1.png)

`C = 100`: all training points correct, boundary pulled toward the outlier.

![SVM decision boundary with C = 100](../../data/support_vector_machines/images/ex6_fig_boundary_linear_c100.png)

**Note.** SVM packages (`svmTrain.m`) add the bias term themselves. Pass raw `x ∈ ℝⁿ`, no column of ones.

## 2. SVMs with Gaussian kernels

Gaussian kernel replaces the inner product with a similarity, giving non-linear boundaries.

![Gaussian kernel](../../data/support_vector_machines/images/math/eq_gaussian_kernel.png)

Component form:

![Gaussian kernel expanded as a sum](../../data/support_vector_machines/images/math/eq_gaussian_kernel_sum.png)

Near 1 for close examples, falls toward 0 with distance. `σ` sets the scale:

- **Small `σ`:** local, wiggly boundary.
- **Large `σ`:** smoother boundary.

scikit-learn takes `γ`:

![gamma in terms of sigma](../../data/support_vector_machines/images/math/eq_gamma.png)

Exercise check, `σ = 2`: **0.324652**.

### Dataset 2

863 examples, no straight-line separation.

![Example Dataset 2](../../data/support_vector_machines/images/ex6_fig_data2.png)

`C = 1`, `σ = 0.1`: boundary wraps the positive region, training accuracy about **98.96%**.

![Gaussian-kernel decision boundary for dataset 2](../../data/support_vector_machines/images/ex6_fig_boundary_gaussian2.png)

### Dataset 3 and model selection

211 training, 200 validation examples. Choose `C`, `σ` on `Xval, yval`, not training data.

![Example Dataset 3](../../data/support_vector_machines/images/ex6_fig_data3.png)

Per `(C, σ)`: train on `(X, y)`, measure wrong-prediction fraction on validation set:

![Cross validation error](../../data/support_vector_machines/images/math/eq_cv_error.png)

Grid for both: `{0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30}`, `8 × 8 = 64` models. Best: **`C = 1`, `σ = 0.1`**, CV error **3.5%**.

![Best Gaussian-kernel decision boundary for dataset 3](../../data/support_vector_machines/images/ex6_fig_boundary_gaussian3.png)

Validation error code: `mean(predictions != yval)`.

## 3. Spam classification

Each email becomes a feature vector `x ∈ ℝⁿ`; `y = 1` spam, `y = 0` not. Linear SVM separates them.

![Sample email](../../data/support_vector_machines/images/ex6_fig_email.png)

URL, address, numbers and amounts differ per email. Classifier should react to entity **type**, not value.

### Preprocessing

- Lower-case.
- Strip HTML.
- URL → `httpaddr`.
- Email address → `emailaddr`.
- Number → `number`.
- `$` → `dollar`.
- Stem words (`discounts`, `discounted` → `discount`).
- Drop non-words and extra whitespace.

![Preprocessed sample email](../../data/support_vector_machines/images/ex6_fig_email_processed.png)

### Vocabulary and word indices

Vocabulary: words seen at least 100 times in the spam corpus, 1899 total. Rare words would cause overfitting.

![Vocabulary list excerpt](../../data/support_vector_machines/images/ex6_fig_vocab.png)

![Vocabulary size](../../data/support_vector_machines/images/math/eq_vocab_size.png)

Each processed word maps to its vocabulary index, unknown words skipped. Sample email gives 53 indices (`anyon` → 86):

![Word indices for the sample email](../../data/support_vector_machines/images/ex6_fig_word_indices.png)

![Word indices equation](../../data/support_vector_machines/images/math/eq_word_indices.png)

### Feature extraction

Binary vector, one entry per vocabulary word:

![Binary email feature](../../data/support_vector_machines/images/math/eq_feature_bit.png)

![Email feature vector](../../data/support_vector_machines/images/math/eq_feature_vector.png)

Sample email: length **1899**, **45 non-zero** entries.

### Training and evaluation

| Set | Examples | Features |
|---|---|---|
| `spam_train.npz` | 4000 | 1899 |
| `spam_test.npz` | 1000 | 1899 |

Linear SVM, `C = 0.1`: exercise gets about **99.8%** train, **98.5%** test. scikit-learn gets **99.825%** train, **98.9%** test.

### Top predictors

Largest positive weights, strongest spam evidence:

![Top predictors for spam](../../data/support_vector_machines/images/ex6_fig_top_predictors.png)

`guarantee`, `remove`, `dollar`, `price` rank high.
