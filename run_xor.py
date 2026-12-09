from datasets import load_xor
from experiments import run, plot_accuracy, experiment_thresholds
from homeostatic_perceptron_q import HomeostaticPerceptronActivation
from classic_perceptron import ClassicPerceptron

HIDDEN_NEURONS = 6
LEARNING_RATE = 0.4
MAX_EPOCH = 2000
ITERATIONS = 20
PLOT_WEIGHT = (1, 2)
WEIGHT_VARIANCE = 0.5

if __name__ == "__main__":
    xor = load_xor()

    # full decay from the start
    # performance_full, last_epoch_full = run(xor, HomeostaticPerceptronActivation, theta=-1, linear=False,
    #                               hidden_neurons=HIDDEN_NEURONS, learning_rate=LEARNING_RATE,
    #                               max_epoch=MAX_EPOCH, plot=True, plot_weight=PLOT_WEIGHT, init_w_variance=WEIGHT_VARIANCE)
    # plot_accuracy(performance_full, last_epoch_full)

    # no decay
    performance_none, last_epoch_none = run(xor, HomeostaticPerceptronActivation, theta=float("inf"), linear=False,
                                  hidden_neurons=HIDDEN_NEURONS, learning_rate=LEARNING_RATE,
                                  max_epoch=MAX_EPOCH, plot=True, plot_weight=PLOT_WEIGHT, init_w_variance=WEIGHT_VARIANCE)
    plot_accuracy(performance_none, last_epoch_none)

    if 1.0 in performance_none["test"]:
        print("first 100% at epoch", performance_none["test"].index(1.0) + 1)
    else:
        print("never reached 100%")
    below = [e for e, acc in enumerate(performance_none["test"]) if acc < 1.0]
    print("stays at 100% from epoch", below[-1] + 2 if below else 1)

    performance, last_epoch = run(xor, HomeostaticPerceptronActivation, theta=1.8, linear=False,
                                  hidden_neurons=HIDDEN_NEURONS, learning_rate=LEARNING_RATE,
                                  max_epoch=MAX_EPOCH, plot=True, plot_weight=PLOT_WEIGHT, init_w_variance=WEIGHT_VARIANCE)
    plot_accuracy(performance, last_epoch)

    if 1.0 in performance["test"]:
        print("first 100% at epoch", performance["test"].index(1.0) + 1)
    else:
        print("never reached 100%")
    below = [e for e, acc in enumerate(performance["test"]) if acc < 1.0]
    print("stays at 100% from epoch", below[-1] + 2 if below else 1)

    # performance, last_epoch = run(xor, ClassicPerceptron, theta=None, linear=False,
    #                               hidden_neurons=HIDDEN_NEURONS, learning_rate=LEARNING_RATE,
    #                               max_epoch=MAX_EPOCH, plot=True,
    #                               init_w_variance=WEIGHT_VARIANCE)
    # plot_accuracy(performance, last_epoch)