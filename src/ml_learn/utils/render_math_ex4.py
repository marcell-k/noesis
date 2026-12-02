"""Render the neural-network-learning equations to PNG files for the Markdown notes."""

from pathlib import Path
from typing import Final

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

DPI: Final = 200
FONT_SIZE: Final = 22
PADDING: Final = 0.2

EQUATIONS: Final[dict[str, str]] = {
    # Feedforward propagation
    "eq_ff_a1": r"a^{(1)} = x",
    "eq_ff_z2": r"z^{(2)} = \Theta^{(1)} a^{(1)}",
    "eq_ff_a2": r"a^{(2)} = g\left(z^{(2)}\right)",
    "eq_ff_z3": r"z^{(3)} = \Theta^{(2)} a^{(2)}",
    "eq_ff_a3": r"a^{(3)} = g\left(z^{(3)}\right) = h_\Theta(x)",
    "eq_ff_bias": r"a_0^{(1)} = a_0^{(2)} = 1",
    "eq_ff_vec_z2": (
        r"Z^{(2)} = A^{(1)}\left(\Theta^{(1)}\right)^T, \qquad"
        r" A^{(2)} = g\left(Z^{(2)}\right)"
    ),
    "eq_ff_vec_z3": (
        r"Z^{(3)} = A^{(2)}\left(\Theta^{(2)}\right)^T, \qquad"
        r" A^{(3)} = g\left(Z^{(3)}\right)"
    ),
    # Labels and cost
    "eq_one_hot": (
        r"y^{(i)} \in \{0,1\}^{K}, \qquad"
        r" y_k^{(i)} = 1\ \text{if } x^{(i)} \text{ is in class } k,"
        r"\ \ 0\ \text{otherwise}"
    ),
    "eq_cost": (
        r"J(\Theta) = \frac{1}{m}\sum_{i=1}^{m}\,\sum_{k=1}^{K}"
        r"\left[-y_k^{(i)}\log\left(\left(h_\Theta(x^{(i)})\right)_k\right)"
        r" - \left(1-y_k^{(i)}\right)\log\left(1-\left(h_\Theta(x^{(i)})\right)_k\right)\right]"
    ),
    "eq_cost_reg": (
        r"J(\Theta) = \frac{1}{m}\sum_{i=1}^{m}\,\sum_{k=1}^{K}"
        r"\left[-y_k^{(i)}\log\left(\left(h_\Theta(x^{(i)})\right)_k\right)"
        r" - \left(1-y_k^{(i)}\right)\log\left(1-\left(h_\Theta(x^{(i)})\right)_k\right)\right]"
        r" + \frac{\lambda}{2m}\left[\sum_{j=1}^{25}\,\sum_{k=1}^{400}"
        r"\left(\Theta_{j,k}^{(1)}\right)^2 + \sum_{j=1}^{10}\,\sum_{k=1}^{25}"
        r"\left(\Theta_{j,k}^{(2)}\right)^2\right]"
    ),
    "eq_cost_reg_general": (
        r"J(\Theta) = \frac{1}{m}\sum_{i=1}^{m}\,\sum_{k=1}^{K}"
        r"\left[-y_k^{(i)}\log\left(\left(h_\Theta(x^{(i)})\right)_k\right)"
        r" - \left(1-y_k^{(i)}\right)\log\left(1-\left(h_\Theta(x^{(i)})\right)_k\right)\right]"
        r" + \frac{\lambda}{2m}\sum_{l=1}^{L-1}\,\sum_{i=1}^{s_l}\,\sum_{j=1}^{s_{l+1}}"
        r"\left(\Theta_{j,i}^{(l)}\right)^2"
    ),
    # Sigmoid and initialization
    "eq_sigmoid": r"g(z) = \frac{1}{1 + e^{-z}}",
    "eq_sigmoid_gradient": r"g'(z) = \frac{d}{dz}g(z) = g(z)\left(1 - g(z)\right)",
    "eq_epsilon_init": (
        r"\epsilon_{\mathrm{init}} = \frac{\sqrt{6}}"
        r"{\sqrt{L_{\mathrm{in}} + L_{\mathrm{out}}}}"
    ),
    "eq_rand_init": (
        r"\Theta^{(l)} \sim \mathrm{Uniform}\left[-\epsilon_{\mathrm{init}},"
        r" \epsilon_{\mathrm{init}}\right], \qquad"
        r" W = \mathrm{rand}(L_{\mathrm{out}}, 1+L_{\mathrm{in}})"
        r"\cdot 2\epsilon_{\mathrm{init}} - \epsilon_{\mathrm{init}}"
    ),
    # Backpropagation
    "eq_bp_delta3": r"\delta_k^{(3)} = a_k^{(3)} - y_k",
    "eq_bp_delta2": (
        r"\delta^{(2)} = \left(\Theta^{(2)}\right)^T \delta^{(3)}"
        r" \odot g'\left(z^{(2)}\right)"
    ),
    "eq_bp_accumulate": (
        r"\Delta^{(l)} = \Delta^{(l)} + \delta^{(l+1)}\left(a^{(l)}\right)^T"
    ),
    "eq_bp_divide": r"D^{(l)}_{ij} = \frac{1}{m}\Delta^{(l)}_{ij}",
    "eq_bp_vec_delta3": r"\delta^{(3)} = A^{(3)} - Y",
    "eq_bp_vec_delta2": (
        r"\delta^{(2)} = \left(\delta^{(3)}\left(\Theta^{(2)}\right)^T\right)_{:,1:}"
        r" \odot g'\left(Z^{(2)}\right)"
    ),
    "eq_bp_vec_D1": (
        r"\Delta^{(1)} = \left(\delta^{(2)}\right)^T A^{(1)}, \qquad"
        r" D^{(1)} = \frac{1}{m}\Delta^{(1)}"
    ),
    "eq_bp_vec_D2": (
        r"\Delta^{(2)} = \left(\delta^{(3)}\right)^T A^{(2)}, \qquad"
        r" D^{(2)} = \frac{1}{m}\Delta^{(2)}"
    ),
    # Gradient checking
    "eq_unroll": (
        r"\theta = \left[\mathrm{vec}\left(\Theta^{(1)}\right);"
        r"\ \mathrm{vec}\left(\Theta^{(2)}\right)\right]"
    ),
    "eq_grad_check_plus": (
        r"\theta^{(i+)} = \theta + \left[0, \dots, \epsilon, \dots, 0\right]^T"
    ),
    "eq_grad_check_minus": (
        r"\theta^{(i-)} = \theta - \left[0, \dots, \epsilon, \dots, 0\right]^T"
    ),
    "eq_grad_check": (
        r"f_i(\theta) \approx \frac{J\left(\theta^{(i+)}\right)"
        r" - J\left(\theta^{(i-)}\right)}{2\epsilon}"
    ),
    "eq_rel_diff": (
        r"\mathrm{relative\ difference} = \frac{\left\|\nabla_{\mathrm{num}}"
        r" - \nabla_{\mathrm{backprop}}\right\|}{\left\|\nabla_{\mathrm{num}}"
        r" + \nabla_{\mathrm{backprop}}\right\|}"
    ),
    # Regularized gradient
    "eq_grad_reg_j0": (
        r"D^{(l)}_{ij} = \frac{1}{m}\Delta^{(l)}_{ij} \qquad \text{for } j = 0"
    ),
    "eq_grad_reg_j1": (
        r"D^{(l)}_{ij} = \frac{1}{m}\Delta^{(l)}_{ij}"
        r" + \frac{\lambda}{m}\Theta^{(l)}_{ij} \qquad \text{for } j \geq 1"
    ),
    # Learning and prediction
    "eq_j_min": r"\min_{\Theta} J(\Theta)",
    "eq_prediction": r"\hat{y} = \arg\max_k \left(h_\Theta(x)\right)_k",
    "eq_accuracy": (
        r"\mathrm{accuracy} = \frac{1}{m}\sum_{i=1}^{m}"
        r"\mathbf{1}\left\{\hat{y}^{(i)} = y^{(i)}\right\} \times 100\%"
    ),
    "eq_hidden_visualization": (
        r"\Theta^{(1)}_{i,1:} \in \mathbb{R}^{400}"
        r" \;\longrightarrow\; 20 \times 20 \text{ image}"
    ),
}

OUTPUT_DIR: Final = (
    Path(__file__).resolve().parents[3] / "data" / "neural_networks_learning" / "images" / "math"
)


def render_equation(name: str, tex: str) -> Path:
    """Render one LaTeX equation to a white-background PNG."""
    path = OUTPUT_DIR / f"{name}.png"
    figure = Figure(figsize=(0.01, 0.01))
    FigureCanvasAgg(figure)
    figure.patch.set_facecolor("white")
    figure.text(
        0,
        0,
        f"${tex}$",
        fontsize=FONT_SIZE,
        color="black",
        ha="left",
        va="bottom",
    )
    figure.savefig(
        path,
        dpi=DPI,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=PADDING,
    )
    return path


def main() -> None:
    """Render all equations used by the neural networks learning notes."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, tex in EQUATIONS.items():
        print(render_equation(name, tex))


if __name__ == "__main__":
    main()
