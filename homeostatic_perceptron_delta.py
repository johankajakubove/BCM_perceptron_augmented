from homeostatic_perceptron import *

class HomeostaticPerceptronDelta(HomeostaticPerceptron):
    signal = "delta"   # learning rates react to delta^2, used for plots

    def __init__(self, layers, activation_functions, learning_rate, theta, linear, seed=None, plot=False, plot_weight=(0, 0)):
        super().__init__(layers, activation_functions, learning_rate, linear=linear, seed=seed,
                         plot=plot, plot_weight=plot_weight)
        self.threshold = theta

    def _phi_with_thresholds(self, learning_rate, i, j, delta, lr_change_start_array):
        lr_change_start = lr_change_start_array[i, j]
        if abs(delta) < self.threshold or lr_change_start > 0:
            if lr_change_start != 0:
                lr_change_start_array[i, j] += 1
                return self.phi(lr_change_start + 1)
            lr_change_start_array[i, j] = 1
            return self.phi(1)
        return learning_rate

    def _phi_with_thresholds_linear(self, learning_rate, delta):
        if delta < self.threshold or learning_rate != self.learning_rate:
            return self.phi_linear(learning_rate)
        return learning_rate

    def BCM_thresholds(self, linear=False):
        i_idxs_hid, j_idxs_hid = np.indices(self.lr_change_start_hidden.shape)
        i_idxs_out, j_idxs_out = np.indices(self.lr_change_start_output.shape)
        delta_hidden = self.window_mean(self.deltas_hidden_means)
        delta_output = self.window_mean(self.deltas_output_means)
        if linear:
            vectorized_phi = np.vectorize(self._phi_with_thresholds_linear)
            self.learning_rates_hidden = vectorized_phi(self.learning_rates_hidden, delta_hidden[i_idxs_hid])
            self.learning_rates_output = vectorized_phi(self.learning_rates_output, delta_output[i_idxs_out])

        else:
            def phi_hidden(lr, i, j, delta):
                return self._phi_with_thresholds(lr, i, j, delta, self.lr_change_start_hidden)

            vrctorized_phi = np.vectorize(phi_hidden, otypes=[float])
            self.learning_rates_hidden = vrctorized_phi(self.learning_rates_hidden,
                                                        i_idxs_hid, j_idxs_hid, delta_hidden[i_idxs_hid])

            def phi_output(lr, i, j, delta):
                return self._phi_with_thresholds(lr, i, j, delta, self.lr_change_start_output)

            vrctorized_phi = np.vectorize(phi_output, otypes=[float])
            self.learning_rates_output = vrctorized_phi(self.learning_rates_output,
                                                        i_idxs_out, j_idxs_out, delta_output[i_idxs_out])

    def plot_all(self, last_epoch):
        # deltas are set to None
        plot_changes.plot_all(self.weights_in_time_input_hidden, None,
                                  self.lr_watch_input_hidden, self.deltas_hidden_means, True, self.arch,
                                  last_epoch, homeostatic=True)
        plot_changes.plot_all(self.weights_in_time_hidden_output, None,
                                  self.lr_watch_hidden_output, self.deltas_output_means, False, self.arch,
                                  last_epoch, homeostatic=True)

