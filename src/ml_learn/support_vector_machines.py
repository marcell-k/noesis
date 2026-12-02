"""Support vector machines and spam classification."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import nltk
import numpy as np
from numpy.typing import NDArray
from sklearn.svm import SVC

plt.rcParams["axes.formatter.limits"] = [-3, 3]
plt.rcParams["font.size"] = 12
plt.rcParams["axes.labelsize"] = 12

type Array = NDArray[np.float64]

# NOTE: all paths are relative, run from the repo root.
# TODO: script runs on import, no main() guard.

# --- 1. Support Vector Machines ---


def plot_data(X: Array, y: Array) -> None:
    """Scatter positive (+) and negative (o) examples in a new figure."""
    # get indices of 1 and 0 y values
    pos = y == 1
    neg = y == 0

    # plot positive (i.e., accepted) points
    plt.figure()
    plt.plot(X[pos, 0], X[pos, 1], "+", color="k", ms=7, mew=2, label="Positive")

    # plot negative (i.e., not accepted) points
    plt.plot(X[neg, 0], X[neg, 1], "o", color="y", ms=7, label="Negative")

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend(loc="best")


def visualize_boundary(X: Array, y: Array, clf: SVC) -> None:
    """Draw the data and the classifier's decision boundary."""
    # plot data on top of boundary
    plot_data(X, y)

    # make classification predictions over a grid of values
    x1 = np.linspace(X[:, 0].min(), X[:, 0].max(), 100)
    x2 = np.linspace(X[:, 1].min(), X[:, 1].max(), 100)
    X1, X2 = np.meshgrid(x1, x2)
    vals = np.zeros(X1.shape)
    for i in range(100):
        this_X = np.vstack((X1[:, i], X2[:, i])).T
        vals[:, i] = clf.predict(this_X)

    plt.contour(X1, X2, vals, levels=[0])


# --- 1.1 Linear and 1.2 Gaussian kernel ---
def compute(file_path: str, kernel: str = "rbf") -> None:
    """Plot a 2-D dataset, then fit and draw SVMs with C = 1 and C = 100 (sigma = 0.1)."""
    a = np.load(file_path)
    X = np.array(a["X"], np.float64)
    y = np.array(a["y"].flatten(), np.float64)

    plot_data(X, y)
    plt.title("Data")
    plt.show()

    sigma = 0.1
    gamma = 1 / 2 / sigma**2  # ignored by the linear kernel

    for C in (1, 100):
        clf = SVC(C=C, kernel=kernel, gamma=gamma)
        clf.fit(X, y)

        # validation error, only datasets with a validation set
        if "Xval" in a:
            p = clf.predict(a["Xval"])
            print(np.mean(p != a["yval"].flatten()))

        visualize_boundary(X, y, clf)
        plt.title(f"C={C:f}")
    plt.show()


# was rbf, notes use a linear kernel here
compute("data/support_vector_machines/linear_boundary.npz", kernel="linear")
compute("data/support_vector_machines/gaussian_boundary.npz")
compute("data/support_vector_machines/validation_boundary.npz")

# --- 1.2.3 Dataset 3: choose C and sigma on the validation set ---
a = np.load("data/support_vector_machines/validation_boundary.npz")  # was ex6_octave/
X = a["X"]
y = a["y"].flatten()
Xval = a["Xval"]
yval = a["yval"].flatten()
Cs = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
sigmas = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]

pmat = np.zeros((len(Cs) ** 2, 3))
ct = 0
for C in Cs:
    for sigma in sigmas:
        gamma = 1 / 2 / sigma**2

        # train SVM with gaussian kernel
        clf = SVC(C=C, kernel="rbf", gamma=gamma)
        clf.fit(X, y)

        # predict with cross-validation set
        p = clf.predict(Xval)

        pmat[ct, :] = C, sigma, np.mean(p != yval)
        ct += 1


ind = np.argmin(pmat[:, 2])
C, sigma = pmat[ind, 0], pmat[ind, 1]
print(C, sigma)  # expect 1, 0.1; a hard-coded sigma = 0.3 override was removed

gamma = 1 / 2 / sigma**2

# train SVM with gaussian kernel
clf = SVC(C=C, kernel="rbf", gamma=gamma)
clf.fit(X, y)

p = clf.predict(Xval)
print(np.mean(p != yval))  # expect about 0.035

visualize_boundary(X, y, clf)
plt.title(f"C={C:f}")
plt.show()


# --- 2. Spam Classification ---


# --- 2.1 Preprocessing Emails ---
def read_file(filename: str) -> str:
    """Return the text of a file."""
    return Path(filename).read_text()


def get_vocab_list() -> dict[str, int]:
    """Read vocab.txt into a word -> 1-based index dict."""
    vocab: dict[str, int] = {}
    for line in read_file("data/support_vector_machines/vocab.txt").splitlines():
        if "\t" in line:
            index, word = line.split("\t", 1)
            vocab[word.strip()] = int(index)
    return vocab


VOCAB = get_vocab_list()  # loaded once, was re-read on every process_email call


def process_email(email_contents: str) -> list[int]:
    """Normalize and stem an email; return vocabulary indices of the words found."""
    word_indices: list[int] = []

    # lower case
    email_contents = email_contents.lower()

    # strip all HTML
    email_contents = re.sub("<[^<>]+>", " ", email_contents)

    # Handle numbers
    email_contents = re.sub("[0-9]+", "number", email_contents)

    # Handle URLS
    email_contents = re.sub(r"(http|https)://[^\s]*", "httpaddr", email_contents)

    # Handle email addresses
    email_contents = re.sub(r"[^\s]+@[^\s]+", "emailaddr", email_contents)

    # handle $ sign
    email_contents = re.sub("[$]+", "dollar", email_contents)

    # tokenize
    tokens = re.split("[ " + re.escape("@$/#.-:&*+=[]?!(){},'\">_<;%") + "]", email_contents)

    stemmer = nltk.stem.PorterStemmer()
    for token in tokens:
        token = re.sub("[^a-zA-Z0-9]", "", token)
        token = stemmer.stem(token.strip())

        if len(token) > 1 and token in VOCAB:
            word_indices.append(VOCAB[token])

    return word_indices


email_contents = read_file("data/support_vector_machines/emails/emailSample1.txt")
print(email_contents)
word_indices = process_email(email_contents)


# --- 2.2 Extracting Features from Emails ---
def email_features(word_indices: list[int]) -> Array:
    """Build the 1899-dim binary vector, 1 where a vocabulary word occurs."""
    n = 1899
    x = np.zeros(n)
    x[np.array(word_indices, dtype=int) - 1] = 1  # int dtype, empty list would fail otherwise

    return x


features = email_features(word_indices)
print(features)  # expect length 1899, 45 non-zero entries

# --- 2.3 Train SVM for spam classification ---
# load in spam training set
a = np.load("data/support_vector_machines/spam_train.npz")
X = a["X"]
y = a["y"].flatten()

a = np.load("data/support_vector_machines/spam_test.npz")
Xtest = a["Xtest"]
ytest = a["ytest"].flatten()
# train data set
C = 0.1
clf = SVC(C=C, kernel="linear")
clf.fit(X, y)
print(f"Training Accuracy = {clf.score(X, y) * 100} percent")  # about 99.8
print(f"Test Accuracy = {clf.score(Xtest, ytest) * 100} percent")  # about 98.5 to 98.9


# --- 2.4 Top predictors of spam ---
index_to_word = {index: word for word, index in VOCAB.items()}
idx = np.argsort(clf.coef_)[0][::-1]  # largest weight first
for i in range(15):
    print(index_to_word[idx[i] + 1])  # +1, vocabulary indices start at 1

# --- 2.5 Test on some examples ---
for name in ("spamSample1", "spamSample2", "emailSample1", "emailSample2"):
    text = read_file(f"data/support_vector_machines/emails/{name}.txt")
    print(text)
    features = email_features(process_email(text))
    print(clf.predict(features.reshape((1, len(features)))))  # 1 = spam
