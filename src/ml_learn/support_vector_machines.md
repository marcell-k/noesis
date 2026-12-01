# Support Vector Machines: Math and Plots

## Symbols

| Symbol | Name | Meaning |
|---|---|---|
| `m` | number of examples | rows of training data (51, 863 or 211 in the 2-D datasets; 4000 in the spam set) |
| `n` | number of features | 2 for the 2-D datasets, 1899 for the spam classifier |
| `x⁽ⁱ⁾` | input | feature vector of the i-th example |
| `xⱼ⁽ⁱ⁾` | feature j | value of feature j in example i |
| `y⁽ⁱ⁾` | label | 1 for a positive/spam example, 0 for a negative/non-spam example |
| `ŷ` | predicted label | the 0 or 1 the classifier outputs |
| `C` | penalty parameter | how strongly misclassified training examples are penalized; large `C` tries to classify every example correctly |
| `σ` | Gaussian bandwidth | how quickly similarity falls to 0 as two examples move apart |
| `K_gaussian` | Gaussian kernel | similarity between two examples |
| `γ` | kernel width parameter | `1 / (2σ²)` in scikit-learn |
| `λ` | regularization strength | `C` plays a role similar to `1/λ` |
| `X`, `y` | training set | the examples used to fit the SVM |
| `Xval`, `yval` | cross validation set | 200 examples used to choose `C` and `σ` for dataset 3 |
| `m_val` | validation examples | number of examples in `Xval` |
| `𝟙` | indicator | 1 when the condition is true, otherwise 0 |
| `vocabList` | vocabulary | the 1899 words the spam classifier can use |
| `wordIndices` | word indices | positions of the words found in an email |
| `x ∈ ℝⁿ` | email feature vector | one binary entry per vocabulary word |
| `xᵢ` | email feature i | 1 if vocabulary word i occurs in the email, otherwise 0 |

## 1. Linear SVM and the C parameter

Data: 51 two-dimensional examples. Positive examples are drawn with `+`, negative examples with `o`. The classes are almost linearly separable, except for one positive outlier at about `(0.1, 4.1)` on the far left.

![Example Dataset 1](../../data/ex6/images/ex6_fig_data1.png)

An SVM finds the boundary with the largest margin between the classes. The parameter `C` controls the trade-off between a wide margin and classifying the training examples correctly:

- **Small `C`:** misclassifications are cheap, so the margin is wide and some points may be ignored.
- **Large `C`:** misclassifications are expensive, so the SVM bends the boundary to classify every training point.

Informally, `C` behaves like the inverse of the regularization parameter `λ` used for logistic regression:

![C is similar to 1 over lambda](../../data/ex6/images/math/eq_c_lambda.png)

With `C = 1`, the boundary lies in the natural gap and ignores the far-left outlier:

![SVM decision boundary with C = 1](../../data/ex6/images/ex6_fig_boundary_linear_c1.png)

With `C = 100`, every training example is classified correctly, but the boundary is pulled toward the outlier and no longer looks like a natural fit:

![SVM decision boundary with C = 100](../../data/ex6/images/ex6_fig_boundary_linear_c100.png)

**Implementation note.** SVM packages such as `svmTrain.m` add the bias feature `x₀ = 1` and learn the intercept `θ₀` automatically. Pass the raw examples `x ∈ ℝⁿ` to the SVM; do not add the column of ones yourself. For dataset 1, `x ∈ ℝ²`.

## 2. SVMs with Gaussian kernels

A linear boundary cannot separate every dataset. The Gaussian kernel turns the SVM into a non-linear classifier by replacing the inner product with a similarity function.

### The Gaussian kernel

The kernel measures how close two examples are:

![Gaussian kernel](../../data/ex6/images/math/eq_gaussian_kernel.png)

Writing the squared norm as a sum over features gives the same expression component by component:

![Gaussian kernel expanded as a sum](../../data/ex6/images/math/eq_gaussian_kernel_sum.png)

The kernel is close to 1 when the examples are almost identical and falls toward 0 as they move apart. The bandwidth `σ` sets the scale:

- **Small `σ`:** similarity drops quickly, so the boundary can be very local and wiggly.
- **Large `σ`:** similarity drops slowly, so the boundary is smoother.

Many SVM libraries, including scikit-learn, use `γ` instead of `σ`:

![gamma in terms of sigma](../../data/ex6/images/math/eq_gamma.png)

For the two examples used in the exercise, with `σ = 2`, the expected kernel value is **0.324652**.

### Example Dataset 2

Dataset 2 has 863 examples and no straight line separates the classes. A Gaussian-kernel SVM can follow the shape of the data:

![Example Dataset 2](../../data/ex6/images/ex6_fig_data2.png)

With `C = 1` and `σ = 0.1`, the decision boundary wraps around the positive region and classifies almost every training example correctly:

![Gaussian-kernel decision boundary for dataset 2](../../data/ex6/images/ex6_fig_boundary_gaussian2.png)

The training accuracy is about **98.96%**.

### Example Dataset 3 and model selection

Dataset 3 has 211 training examples and 200 cross validation examples. The task is to choose `C` and `σ` using `Xval, yval`, not the training set:

![Example Dataset 3](../../data/ex6/images/ex6_fig_data3.png)

For each candidate pair `(C, σ)`, train on `(X, y)` and measure the fraction of validation examples that are classified incorrectly:

![Cross validation error](../../data/ex6/images/math/eq_cv_error.png)

A practical grid is the same multiplicative sequence for both parameters:

`C, σ ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30}`.

That is `8 × 8 = 64` trained models. The best pair in this exercise is **`C = 1`, `σ = 0.1`**, with a cross validation error of **3.5%**:

![Best Gaussian-kernel decision boundary for dataset 3](../../data/ex6/images/ex6_fig_boundary_gaussian3.png)

**Implementation tip.** For classification, the validation error is simply the fraction of wrong predictions, for example `mean(predictions != yval)`.

## 3. Spam classification

The second half of the exercise builds a spam filter. Each email becomes a feature vector `x ∈ ℝⁿ`, and the label is `y = 1` for spam or `y = 0` for non-spam. A linear SVM then separates the two classes.

![Sample email](../../data/ex6/images/ex6_fig_email.png)

The sample email contains a URL, an email address, numbers and dollar amounts. The exact URL or amount is different in almost every email, so the classifier should react to the **type** of entity, not its specific value.

### Preprocessing

The text is normalized before features are extracted:

- **Lower-casing:** `IndIcaTE` and `indicate` become the same word.
- **Stripping HTML:** all HTML tags are removed.
- **Normalizing URLs:** every URL becomes `httpaddr`.
- **Normalizing email addresses:** every address becomes `emailaddr`.
- **Normalizing numbers:** every number becomes `number`.
- **Normalizing dollars:** every `$` becomes `dollar`.
- **Word stemming:** `discount`, `discounts`, `discounted` and `discounting` all become `discount`.
- **Removing non-words:** punctuation and extra whitespace are removed.

After these steps the sample email looks like this:

![Preprocessed sample email](../../data/ex6/images/ex6_fig_email_processed.png)

The text is easier to work with, even though it contains stems and word fragments.

### Vocabulary and word indices

The vocabulary contains only words that occur at least 100 times in the spam corpus. This keeps rare words from causing overfitting. The resulting list has 1899 words:

![Vocabulary list excerpt](../../data/ex6/images/ex6_fig_vocab.png)

![Vocabulary size](../../data/ex6/images/math/eq_vocab_size.png)

Each word in the preprocessed email is mapped to its index in the vocabulary. Words that are not in the vocabulary are skipped. For the sample email the indices begin and end like this:

![Word indices for the sample email](../../data/ex6/images/ex6_fig_word_indices.png)

![Word indices equation](../../data/ex6/images/math/eq_word_indices.png)

For example, `anyon` maps to index 86, and the full email produces 53 word indices.

### Feature extraction

Each email becomes a binary vector with one entry per vocabulary word:

![Binary email feature](../../data/ex6/images/math/eq_feature_bit.png)

![Email feature vector](../../data/ex6/images/math/eq_feature_vector.png)

The sample email has length **1899** and **45 non-zero entries**.

### Training and evaluation

The spam data are already converted to feature vectors:

| Set | Examples | Features | Purpose |
|---|---|---|---|
| `spamTrain.mat` | 4000 | 1899 | fit the SVM |
| `spamTest.mat` | 1000 | 1899 | estimate performance on unseen email |

A linear SVM with `C = 0.1` gives a training accuracy of about **99.8%** and a test accuracy of about **98.5%** in the exercise. Running the same model with scikit-learn gives **99.825%** on the training set and **98.9%** on the test set.

### Top predictors for spam

The words with the largest positive SVM weights are the strongest evidence for spam:

![Top predictors for spam](../../data/ex6/images/ex6_fig_top_predictors.png)

Words such as `guarantee`, `remove`, `dollar` and `price` are among the top predictors. An email containing several of them is likely to be classified as spam.

### Optional exercises

- Run the classifier on `emailSample1.txt`, `emailSample2.txt`, `spamSample1.txt` and `spamSample2.txt`, and try your own emails.
- Build a new dataset from the original SpamAssassin Public Corpus, run the preprocessing and feature extraction functions on each email, and split the result into training, validation and test sets.
- Try a highly optimized SVM toolbox such as LIBSVM for larger datasets.

## Reference values

| Quantity | Value |
|---|---|
| dataset 1 examples | 51 |
| dataset 2 examples | 863 |
| dataset 3 training / validation examples | 211 / 200 |
| Gaussian kernel value, `σ = 2` | 0.324652 |
| dataset 1 training accuracy, `C = 1` | 98.04% |
| dataset 1 training accuracy, `C = 100` | 100% |
| dataset 3 best `C` | 1 |
| dataset 3 best `σ` | 0.1 |
| dataset 3 cross validation error | 3.5% |
| vocabulary size | 1899 |
| sample email non-zero features | 45 |
| spam training examples | 4000 |
| spam test examples | 1000 |
| spam training accuracy | about 99.8% |
| spam test accuracy | about 98.5% (PDF), 98.9% with scikit-learn |

## Implementation notes

The reference exercise uses `svmTrain.m` and `svmPredict.m` for training and prediction, `gaussianKernel.m` for the kernel, `dataset3Params.m` for the parameter search, `processEmail.m` for preprocessing and `emailFeatures.m` for feature extraction. In this repository, `support_vector_machines.py` implements the same steps in Python with scikit-learn:

- `plot_data` and `visualize_boundary` draw the examples and the decision boundary.
- `compute` loads a dataset, trains an `SVC` and prints the validation error.
- The Gaussian kernel is provided by `SVC(kernel="rbf", gamma=1 / (2 * sigma**2))`.
- The `C` and `σ` search loops over the same 8 × 8 grid and computes the validation error for each pair.
- `process_email` lower-cases, normalizes and stems the text, then maps tokens to vocabulary indices.
- `email_features` builds the 1899-dimensional binary vector.
- A linear `SVC(C=0.1, kernel="linear")` trains the spam classifier; `clf.coef_` gives the word weights.

The figures and equations in these notes are generated by `utils/make_figures_ex6.py` and `utils/render_math_ex6.py`.
