import numpy as np
import matplotlib.pyplot as plt

from datasets import load_xor, load_iris_split
from experiments import run, architecture, SIGMOID, SOFTMAX, SEED
from homeostatic_perceptron_q import HomeostaticPerceptronActivation
from homeostatic_perceptron_psi import HomeostaticPerceptronPsi

LAMBDA = 1.0


def first_100(performance):
    return performance["test"].index(1.0) + 1 if 1.0 in performance["test"] else None


def test(name, dataset, hidden_neurons, learning_rate, max_epoch, weight_variance):
    print(f"\n===== {name} =====")

    # 1) old model unchanged: compare with a run from BEFORE editing homeostatic_perceptron.py
    perf_old, _ = run(dataset, HomeostaticPerceptronActivation, theta=float("inf"), linear=False,
                      hidden_neurons=hidden_neurons, learning_rate=learning_rate,
                      max_epoch=max_epoch, init_w_variance=weight_variance)
    print("old model, first 100% at epoch:", first_100(perf_old), " final test:", perf_old["test"][-1])

    # 2) psi model: is psi ever negative (LTD)?
    net = HomeostaticPerceptronPsi(architecture(dataset, hidden_neurons), [SIGMOID, SOFTMAX], learning_rate,
                                   LAMBDA, False, seed=SEED, init_w_variance=weight_variance)
    perf_psi, _ = net.training_cycle(max_epoch, *dataset, 1)
    print("psi model, first 100% at epoch:", first_100(perf_psi), " final test:", perf_psi["test"][-1])
    print("LTD share max, hidden:", np.max(net.ltd_share["hidden"]), " output:", np.max(net.ltd_share["output"]))

    plt.figure()
    plt.plot(net.ltd_share["hidden"], label="hidden")
    plt.plot(net.ltd_share["output"], label="output")
    plt.title(f"{name}: share of ψ < 0 (LTD)")
    plt.xlabel("step"); plt.ylabel("share of ψ < 0"); plt.legend()
    plt.savefig(f"{name.lower()}_psi_ltd_share.pdf", bbox_inches="tight")

    # 3) comparison: BP vs psi
    plt.figure()
    plt.plot(perf_old["test"], label="BP")
    plt.plot(perf_psi["test"], label="BP-BCM (ψ)")
    plt.title(f"{name}: test accuracy")
    plt.xlabel("epoch"); plt.ylabel("test accuracy"); plt.legend()
    plt.savefig(f"{name.lower()}_bp_vs_psi.pdf", bbox_inches="tight")

def sweep(name, dataset, hidden_neurons, max_epoch, weight_variance, lambdas, alphas, taus):
    print(f"\n===== {name} sweep =====")
    for tau in taus:
        for a in alphas:
            for lam in lambdas:
                net = HomeostaticPerceptronPsi(architecture(dataset, hidden_neurons), [SIGMOID, SOFTMAX], a, lam,
                                               False, seed=SEED, init_w_variance=weight_variance)
                net.TAU = tau  # overrides the default 100 for this run
                perf, _ = net.training_cycle(max_epoch, *dataset, 1)
                print(
                    f"τ={tau:<4} α={a:<4} λ={lam:<4} final test {perf['test'][-1]:.3f}  first 100% {first_100(perf)}  "
                    f"LTD hidden {np.mean(net.ltd_share['hidden']):.3f}  output {np.mean(net.ltd_share['output']):.3f}")


if __name__ == "__main__":
    # test("XOR", load_xor(), hidden_neurons=6, learning_rate=0.4, max_epoch=2000, weight_variance=0.5)
    # test("Iris", load_iris_split(), hidden_neurons=9, learning_rate=0.4, max_epoch=50, weight_variance=0.02)
    # plt.show()

    # testing every combination of a few values (α, λ, τ)
    sweep("XOR", load_xor(), 6, 2000, 0.5, lambdas=[1, 5, 10, 20], alphas=[0.4, 2, 4], taus=[10, 50, 100])
    sweep("Iris", load_iris_split(), 9, 50, 0.02, lambdas=[1, 5, 10, 20], alphas=[0.4, 2, 4], taus=[10, 50, 100])