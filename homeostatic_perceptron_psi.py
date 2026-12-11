from homeostatic_perceptron import *

class HomeostaticPerceptronPsi(HomeostaticPerceptron):
    signal = "delta"
    TAU = 100   # in samples

    def __init__(self, layers, activation_functions, learning_rate, theta, linear, seed=None, plot=False,
                 plot_weight=(0, 0), init_w_variance=0.02):
        super().__init__(layers, activation_functions, learning_rate, linear=linear, seed=seed,
                         plot=plot, plot_weight=plot_weight, init_w_variance=init_w_variance)
        self.threshold = theta   # theta is lambda here
        self.avg_delta2 = {"hidden": 0.0, "output": 0.0}
        self.ltd_share = {"hidden": [], "output": []}   # for checking: share of psi < 0

    def psi(self, delta, layer):
        self.avg_delta2[layer] += (np.mean(delta ** 2, axis=1, keepdims=True) - self.avg_delta2[layer]) / self.TAU
        psi = np.abs(delta) - self.threshold * self.avg_delta2[layer]
        self.ltd_share[layer].append(np.mean(psi < 0))
        return psi

    def BCM_thresholds(self, linear=False):
        pass