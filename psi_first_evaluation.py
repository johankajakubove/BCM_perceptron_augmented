from experiments import architecture, SIGMOID, SOFTMAX, SEED
import numpy as np
import matplotlib.pyplot as plt
from homeostatic_perceptron_psi import *

net = HomeostaticPerceptronPsi(architecture(xor, HIDDEN_NEURONS), [SIGMOID, SOFTMAX], LEARNING_RATE, 1.0, False,
                               seed=SEED, init_w_variance=WEIGHT_VARIANCE)
perf, last = net.training_cycle(MAX_EPOCH, *xor, 1)
plt.plot(net.ltd_share["hidden"], label="hidden"); plt.plot(net.ltd_share["output"], label="output")
plt.ylabel("share of ψ < 0 (LTD)"); plt.xlabel("step"); plt.legend(); plt.show()