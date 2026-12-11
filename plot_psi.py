import numpy as np
import matplotlib.pyplot as plt

from datasets import load_iris_split
from experiments import run, architecture, SIGMOID, SOFTMAX, SEED
from homeostatic_perceptron_q import HomeostaticPerceptronActivation
from homeostatic_perceptron_psi import HomeostaticPerceptronPsi

plt.rcParams.update({"font.size": 12})

HIDDEN, MAX_EPOCH = 9, 50
BP_ALPHA = 0.4
PSI_ALPHA, PSI_LAMBDA, PSI_TAU = 4, 5, 100


def per_epoch(values, epochs):
    # one value per training step -> mean per epoch
    return np.array(values).reshape(epochs, -1).mean(axis=1)


if __name__ == "__main__":
    iris = load_iris_split()

    # BP (old model without decay)
    perf_bp, _ = run(iris, HomeostaticPerceptronActivation, theta=float("inf"), linear=False,
                     hidden_neurons=HIDDEN, learning_rate=BP_ALPHA, max_epoch=MAX_EPOCH)

    # BP-BCM (psi)
    net = HomeostaticPerceptronPsi(architecture(iris, HIDDEN), [SIGMOID, SOFTMAX], PSI_ALPHA, PSI_LAMBDA,
                                   False, seed=SEED)
    net.TAU = PSI_TAU
    perf_psi, _ = net.training_cycle(MAX_EPOCH, *iris, 1)

    epochs = np.arange(1, MAX_EPOCH + 1)

    # ---- Figure 1: accuracy + LTD share ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))

    ax1.plot(epochs, perf_bp["test"], color="grey", label=f"BP (α={BP_ALPHA})")
    ax1.plot(epochs, perf_psi["test"], color="tab:red", label=f"BP-BCM ψ (α={PSI_ALPHA}, λ={PSI_LAMBDA})")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("test accuracy"); ax1.set_ylim(0, 1.02)
    ax1.set_title("Iris: test accuracy"); ax1.legend(loc="lower right", fontsize=10)

    ax2.plot(epochs, per_epoch(net.ltd_share["hidden"], MAX_EPOCH), color="tab:blue", label="hidden layer")
    ax2.plot(epochs, per_epoch(net.ltd_share["output"], MAX_EPOCH), color="tab:green", label="output layer")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("share of ψ < 0"); ax2.set_ylim(0, 1)
    ax2.set_title("Iris: LTD share (ψ < 0)"); ax2.legend(loc="upper right", fontsize=10)

    fig.tight_layout()
    fig.savefig("iris_psi_accuracy_ltd.pdf", bbox_inches="tight")

    # ---- Figure 2: final accuracy vs lambda (numbers from the sweep, α=4, τ=100) ----
    lambdas = [1, 5, 10, 20]
    xor_acc = [1.0, 1.0, 0.75, 0.5]
    iris_acc = [0.933, 0.933, 0.4, 0.267]

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(lambdas, xor_acc, "o-", color="tab:purple", label="XOR")
    ax.plot(lambdas, iris_acc, "s-", color="tab:orange", label="Iris")
    ax.axhline(0.5, color="tab:purple", ls=":", lw=1)       # XOR chance
    ax.axhline(1 / 3, color="tab:orange", ls=":", lw=1)     # Iris chance
    ax.set_xticks(lambdas)
    ax.set_xlabel("λ"); ax.set_ylabel("final test accuracy"); ax.set_ylim(0, 1.05)
    ax.set_title(f"Effect of λ (α={PSI_ALPHA}, τ={PSI_TAU})"); ax.legend(fontsize=10)

    fig.tight_layout()
    fig.savefig("psi_lambda_effect.pdf", bbox_inches="tight")
    plt.show()