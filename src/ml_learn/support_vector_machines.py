from collections import OrderedDict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as si
from numpy.typing import NDArray
from sklearn.svm import SVC

plt.rcParams["axes.formatter.limits"] = [-3, 3]
plt.rcParams["font.size"] = 12
plt.rcParams["axes.labelsize"] = 12

type Array = NDArray[np.float64]

# --- 1. Support Vector Machines ---


def plot_data(X: Array, y: Array) -> None:
    # get indices of 1 and 0 y values
    pos = y == 1
    neg = y == 0

    # plot positive (i.e., accepted) points
    plt.figure()
    plt.plot(X[pos, 0], X[pos, 1], "+", color="k", ms=7, mew=2)

    # plot negative (i.e., not accepted) points
    plt.plot(X[neg, 0], X[neg, 1], "o", color="y", ms=7)


def visualize_boundary(X: Array, y: Array, clf):
    # plot data on top of bounary
    plot_data(X, y)

    # make classification predictions over a grid of values
    x1 = np.linspace(X[:, 0].min(), X[:, 0].max(), 100)
    x2 = np.linspace(X[:, 1].min(), X[:, 1].max(), 100)
    X1, X2 = np.meshgrid(x1, x2)
    vals = np.zeros(X1.shape)
    for i in range(100):
        this_X = np.vstack((X1[:, i], X2[:, i])).T
        vals[:, i] = clf.predict(this_X)

    plt.contour(X1, X2, vals, [0, 0])


# --- 1.2 Gaussian Kernel ---
def compute(file_path: str):
    a = si.loadmat(file_path)
    X = np.array(a["X"], np.float64)
    y = np.array(a["y"].flatten(), np.float64)
    X = a["X"]
    y = a["y"].flatten()
    is_xval = False
    if "Xval" in a:
        Xval = a["Xval"]
        yval = a["yval"].flatten()
        is_xval = True
    plot_data(X, y)
    plt.show()

    C = 1
    sigma = 0.1
    gamma = 1 / 2 / sigma**2

    # train SVM with gaussian kernel
    clf = SVC(C=C, kernel="rbf", gamma=gamma)
    clf.fit(X, y)

    visualize_boundary(X, y, clf)
    plt.title(f"C={C:f}")

    C = 100
    sigma = 0.1
    gamma = 1 / 2 / sigma**2

    # train SVM with gaussian kernel
    clf = SVC(C=C, kernel="rbf", gamma=gamma)
    clf.fit(X, y)

    if is_xval:
        p = clf.predict(Xval)
        print(np.mean(p != yval))

        visualize_boundary(X, y, clf)
        plt.title(f"C={C:f}")


compute("data/ex6/ex6data1.mat")
compute("data/ex6/ex6data2.mat")
compute("data/ex6/ex6data3.mat")

a = si.loadmat("ex6_octave/ex6data3.mat")
X = a["X"]
y = a["y"].flatten()
Xval = a["Xval"]
yval = a["yval"].flatten()
Cs = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
sigmas = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]

pmat = np.zeros((len(Cs) ** 2, 3))
ct = 0
for _ii, C in enumerate(Cs):
    for _jj, sigma in enumerate(sigmas):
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
print(C, sigma)
sigma = 0.3

gamma = 1 / 2 / sigma**2

# train SVM with gaussian kernel
clf = SVC(C=C, kernel="rbf", gamma=gamma)
clf.fit(X, y)

p = clf.predict(Xval)
print(np.mean(p != yval))

visualize_boundary(X, y, clf)
plt.title(f"C={C:f}")


# --- 2. Spam Classification ---
import re

import nltk


# --- 2.1 Preprocessing Emails
def read_file(filename: str):
    with Path(filename).open() as fid:
        file_contents = fid.read()
    return file_contents


def get_vocabList():
    # read vocab file
    vfile = np.genfromtxt("ex6_octave/vocab.txt", dtype="S42")

    # dictionary
    x = OrderedDict()
    for ct, word in vfile:
        x[word] = int(ct)

    return x


def process_email(email_contents):
    # get Vocabulary
    vocab = get_vocabList()

    # Init word indices
    word_indices = []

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

        if len(token) > 1 and token in vocab:
            word_indices.append(vocab[str(token)])

    return word_indices


email_contents = read_file("data/ex6/emailSample1.txt")
print(email_contents)
word_indices = process_email(email_contents)


# --- 2.2 Extracting Features from Emails ---
def email_features(word_indices):
    n = 1899
    x = np.zeros(n)
    x[np.array(word_indices) - 1] = 1

    return x


features = email_features(word_indices)
print(features)
# --- 2.3 Train SVM for spam classification ---
# load in spam training set
a = a = si.loadmat("data/ex6/spamTrain.mat")
X = a["X"]
y = a["y"].flatten()

a = si.loadmat("data/ex6/spamTest.mat")
Xtest = a["Xtest"]
ytest = a["ytest"].flatten()
# train data set
C = 0.1
clf = SVC(C=C, kernel="linear")
clf.fit(X, y)
SVC(
    C=0.1,
    cache_size=200,
    class_weight=None,
    coef0=0.0,
    decision_function_shape=None,
    degree=3,
    gamma="auto",
    kernel="linear",
    max_iter=-1,
    probability=False,
    random_state=None,
    shrinking=True,
    tol=0.001,
    verbose=False,
)
print(f"Trainin Accuracy = {clf.score(X, y) * 100} percent")
print(f"Test Accuracy = {clf.score(Xtest, ytest) * 100} percent")


# --- 2.4 Top classifiers ---
idx = np.argsort(clf.coef_)[0][::-1]
vocab_list = get_vocabList()
for i in range(15):
    print(vocab_list.keys()[idx[i]])


# --- 2.5 Test on some examples ---
ex1 = read_file("data/ex6/spamSample1.txt")
word_indices = process_email(ex1)
features = email_features(word_indices)
print(ex1)
p = clf.predict(features.reshape((1, len(features))))
print(p)

ex2 = read_file("data/ex6/spamSample2.txt")
word_indices = process_email(ex2)
features = email_features(word_indices)
print(ex2)

p = clf.predict(features.reshape((1, len(features))))
print(p)
ex3 = read_file("data/ex6/emailSample1.txt")
word_indices = process_email(ex3)
features = email_features(word_indices)
print(ex3)
p = clf.predict(features.reshape((1, len(features))))
print(p)

ex4 = read_file("data/ex6/emailSample2.txt")
word_indices = process_email(ex4)
features = email_features(word_indices)
print(ex4)
p = clf.predict(features.reshape((1, len(features))))
print(p)
