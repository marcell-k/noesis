"""Generate the figures for the ex6 support vector machines notes."""

import re
import textwrap
from pathlib import Path
from typing import Final

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes  # noqa: TC002
from sklearn.svm import SVC

type Matrix = npt.NDArray[np.float64]

ROOT: Final = Path(__file__).resolve().parents[3]
DATA_DIR: Final = ROOT / "data" / "support_vector_machines"
OUTPUT_DIR: Final = ROOT / "data" / "support_vector_machines" / "images"

POSITIVE_COLOR: Final = "black"
NEGATIVE_COLOR: Final = "#e6b800"
BOUNDARY_COLOR: Final = "#1f77b4"
CS: Final = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
SIGMAS: Final = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
TOP_PREDICTORS: Final = [
    "our",
    "click",
    "remov",
    "guarante",
    "visit",
    "basenumb",
    "dollar",
    "will",
    "price",
    "pleas",
    "nbsp",
    "most",
    "lo",
    "ga",
    "dollarnumb",
]


def load_dataset(name: str) -> tuple[Matrix, Matrix, Matrix | None, Matrix | None]:
    """Load one of the three 2-D SVM data sets."""
    data = np.load(DATA_DIR / f"{name}.npz")
    X = np.asarray(data["X"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.float64).flatten()
    Xval = np.asarray(data["Xval"], dtype=np.float64) if "Xval" in data else None
    yval = (
        np.asarray(data["yval"], dtype=np.float64).flatten() if "yval" in data else None
    )
    return X, y, Xval, yval


def plot_data(ax: Axes, X: Matrix, y: Matrix) -> None:
    """Scatter the positive and negative examples."""
    positive, negative = y == 1, y == 0
    ax.plot(
        X[positive, 0],
        X[positive, 1],
        "+",
        color=POSITIVE_COLOR,
        ms=8,
        mew=1.8,
        label="Positive (y = 1)",
    )
    ax.plot(
        X[negative, 0],
        X[negative, 1],
        "o",
        color=NEGATIVE_COLOR,
        ms=7,
        markeredgecolor="#b38f00",
        label="Negative (y = 0)",
    )
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")


def plot_boundary(ax: Axes, X: Matrix, y: Matrix, clf: SVC) -> None:
    """Draw the SVM decision boundary on top of the data."""
    plot_data(ax, X, y)
    x1 = np.linspace(X[:, 0].min() - 0.05, X[:, 0].max() + 0.05, 300)
    x2 = np.linspace(X[:, 1].min() - 0.05, X[:, 1].max() + 0.05, 300)
    X1, X2 = np.meshgrid(x1, x2)
    scores = clf.decision_function(np.column_stack((X1.ravel(), X2.ravel())))
    ax.contour(
        X1,
        X2,
        scores.reshape(X1.shape),
        levels=[0],
        colors=BOUNDARY_COLOR,
        linewidths=1.8,
    )


def save_figure(ax: Axes, path: Path, title: str) -> None:
    """Add a title and legend and save the axes to a PNG."""
    ax.set_title(title)
    ax.legend(loc="best", frameon=False)
    ax.figure.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(ax.figure)


def make_svm_figures() -> None:
    """Create the data and boundary figures for datasets 1, 2 and 3."""
    X, y, _, _ = load_dataset("linear_boundary")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_data(ax, X, y)
    ax.legend(loc="best", frameon=False)
    ax.set_title("Example Dataset 1")
    fig.savefig(OUTPUT_DIR / "ex6_fig_data1.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    for C in (1, 100):
        clf = SVC(C=C, kernel="linear").fit(X, y)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        plot_boundary(ax, X, y, clf)
        save_figure(
            ax,
            OUTPUT_DIR / f"ex6_fig_boundary_linear_c{C}.png",
            f"SVM Decision Boundary with C = {C}",
        )

    X, y, _, _ = load_dataset("gaussian_boundary")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_data(ax, X, y)
    ax.legend(loc="best", frameon=False)
    ax.set_title("Example Dataset 2")
    fig.savefig(OUTPUT_DIR / "ex6_fig_data2.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    clf = SVC(C=1, kernel="rbf", gamma=1 / (2 * 0.1**2)).fit(X, y)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_boundary(ax, X, y, clf)
    save_figure(
        ax,
        OUTPUT_DIR / "ex6_fig_boundary_gaussian2.png",
        "SVM (Gaussian Kernel) Decision Boundary",
    )

    X, y, Xval, yval = load_dataset("validation_boundary")
    if Xval is None or yval is None:
        msg = "validation_boundary.npz must contain Xval and yval"
        raise ValueError(msg)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_data(ax, X, y)
    ax.legend(loc="best", frameon=False)
    ax.set_title("Example Dataset 3")
    fig.savefig(OUTPUT_DIR / "ex6_fig_data3.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    best_error, best_C, best_sigma = np.inf, CS[0], SIGMAS[0]
    for C in CS:
        for sigma in SIGMAS:
            clf = SVC(C=C, kernel="rbf", gamma=1 / (2 * sigma**2)).fit(X, y)
            error = float(np.mean(clf.predict(Xval) != yval))
            if error < best_error:
                best_error, best_C, best_sigma = error, C, sigma

    clf = SVC(C=best_C, kernel="rbf", gamma=1 / (2 * best_sigma**2)).fit(X, y)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_boundary(ax, X, y, clf)
    save_figure(
        ax,
        OUTPUT_DIR / "ex6_fig_boundary_gaussian3.png",
        f"Best Gaussian SVM: C = {best_C}, sigma = {best_sigma}",
    )
    print(f"dataset 3 best: C={best_C}, sigma={best_sigma}, CV error={best_error:.4f}")


def load_vocab() -> dict[str, int]:
    """Read vocab.txt into a word -> index dictionary."""
    vocab: dict[str, int] = {}
    for line in (DATA_DIR / "vocab.txt").read_text().splitlines():
        if "\t" in line:
            index, word = line.split("\t", 1)
            vocab[word.strip()] = int(index)
    return vocab


def normalize_email(text: str) -> list[str]:
    """Apply the exercise's preprocessing steps and return the tokens."""
    text = text.lower()
    text = re.sub("<[^<>]+>", " ", text)
    text = re.sub("[0-9]+", "number", text)
    text = re.sub(r"(http|https)://[^\s]*", "httpaddr", text)
    text = re.sub(r"[^\s]+@[^\s]+", "emailaddr", text)
    text = re.sub("[$]+", "dollar", text)
    separators = "[ " + re.escape("@$/#.-:&*+=[]?!(){},'\">_<;%") + "]"
    stemmer = nltk.stem.PorterStemmer()
    tokens: list[str] = []
    for raw_token in re.split(separators, text):
        token = re.sub("[^a-zA-Z0-9]", "", raw_token).strip()
        token = stemmer.stem(token)
        if token:
            tokens.append(token)
    return tokens


def render_text_figure(
    lines: list[str],
    path: Path,
    title: str,
    *,
    width: int = 78,
    font_size: float = 8.5,
) -> None:
    """Render plain text as a monospace figure, wrapping long lines."""
    wrapped: list[str] = []
    for line in lines:
        if line.strip():
            wrapped.extend(textwrap.wrap(line, width=width) or [""])
        else:
            wrapped.append("")
    height = max(2.0, 0.19 * len(wrapped) + 0.9)
    fig = plt.figure(figsize=(7.4, height))
    fig.patch.set_facecolor("white")
    fig.text(0.02, 0.97, title, fontsize=11, fontweight="bold", va="top")
    fig.text(
        0.02,
        0.90,
        "\n".join(wrapped),
        fontsize=font_size,
        family="monospace",
        va="top",
        linespacing=1.35,
    )
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_spam_figures() -> None:
    """Create the email, vocabulary and top-predictor figures."""
    email = (DATA_DIR / "emails" / "emailSample1.txt").read_text().strip()
    render_text_figure(email.splitlines(), OUTPUT_DIR / "ex6_fig_email.png", "Sample Email")

    tokens = normalize_email(email)
    render_text_figure(
        [" ".join(tokens)],
        OUTPUT_DIR / "ex6_fig_email_processed.png",
        "Preprocessed Sample Email",
    )

    vocab = load_vocab()
    word_indices = [vocab[token] for token in tokens if len(token) > 1 and token in vocab]
    vocab_excerpt = [
        (1, "aa"),
        (2, "ab"),
        (3, "abil"),
        (4, "abl"),
        (5, "about"),
        (86, "anyon"),
        (916, "know"),
        (1898, "zero"),
        (1899, "zip"),
    ]
    render_text_figure(
        [f"{index:4d}  {word}" for index, word in vocab_excerpt],
        OUTPUT_DIR / "ex6_fig_vocab.png",
        "Vocabulary List (excerpt)",
    )
    rows = [
        ", ".join(str(i) for i in word_indices[start : start + 8])
        for start in range(0, len(word_indices), 8)
    ]
    render_text_figure(
        rows,
        OUTPUT_DIR / "ex6_fig_word_indices.png",
        "Word Indices for Sample Email",
    )

    train = np.load(DATA_DIR / "spam_train.npz")
    X = np.asarray(train["X"], dtype=np.float64)
    y = np.asarray(train["y"], dtype=np.float64).flatten()
    clf = SVC(C=0.1, kernel="linear").fit(X, y)
    coef = clf.coef_.ravel()
    values = [float(coef[vocab[word] - 1]) for word in TOP_PREDICTORS]

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    positions = np.arange(len(TOP_PREDICTORS))
    ax.barh(positions, values, color="#1f77b4")
    ax.set_yticks(positions, TOP_PREDICTORS)
    ax.invert_yaxis()
    ax.set_xlabel("SVM weight")
    ax.set_title("Top predictors for spam")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ex6_fig_top_predictors.png", dpi=130, facecolor="white")
    plt.close(fig)


def main() -> None:
    """Generate all ex6 figures."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    make_svm_figures()
    make_spam_figures()


if __name__ == "__main__":
    main()
