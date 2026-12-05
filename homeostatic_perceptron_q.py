from homeostatic_perceptron import *

class HomeostaticPerceptronActivation(HomeostaticPerceptron):
    signal = "q"   # learning rates react to q (net input^2), used for plots

    def __init__(self, layers, activation_functions, learning_rate, theta, linear, seed=None, plot=False, plot_weight=(0, 0), init_w_variance=0.02):
        super().__init__(layers, activation_functions, learning_rate, linear=linear, seed=seed,
                         plot=plot, plot_weight=plot_weight, init_w_variance=init_w_variance)
        self.threshold = theta

    def _phi_with_thresholds(self, learning_rate, i, j, q, lr_change_start_array):
        lr_change_start = lr_change_start_array[i, j]
        if q > self.threshold or lr_change_start > 0:
            if lr_change_start != 0:
                lr_change_start_array[i, j] += 1
                return self.phi(lr_change_start + 1)
            lr_change_start_array[i, j] = 1
            return self.phi(1)
        return learning_rate

    def _phi_with_thresholds_linear(self, learning_rate, q):
        if q > self.threshold or learning_rate != self.learning_rate:
            return self.phi_linear(learning_rate)
        return learning_rate

    def BCM_thresholds(self, linear=False):
        i_idxs_hid, j_idxs_hid = np.indices(self.lr_change_start_hidden.shape)
        i_idxs_out, j_idxs_out = np.indices(self.lr_change_start_output.shape)
        q_hidden = self.window_mean(self.q_hidden_means)
        q_output = self.window_mean(self.q_output_means)

        if linear:
            vrctorized_phi = np.vectorize(self._phi_with_thresholds_linear)
            self.learning_rates_hidden = vrctorized_phi(self.learning_rates_hidden, q_hidden[i_idxs_hid])
            self.learning_rates_output = vrctorized_phi(self.learning_rates_output, q_output[i_idxs_out])

        else:
            def phi_hidden(lr, i, j, q):
                return self._phi_with_thresholds(lr, i, j, q, self.lr_change_start_hidden)

            vrctorized_phi = np.vectorize(phi_hidden, otypes=[float])
            self.learning_rates_hidden = vrctorized_phi(self.learning_rates_hidden,
                                                        i_idxs_hid, j_idxs_hid, q_hidden[i_idxs_hid])

            def phi_output(lr, i, j, q):
                return self._phi_with_thresholds(lr, i, j, q, self.lr_change_start_output)

            vrctorized_phi = np.vectorize(phi_output, otypes=[float])
            self.learning_rates_output = vrctorized_phi(self.learning_rates_output,
                                                        i_idxs_out, j_idxs_out, q_output[i_idxs_out])

    def plot_all(self, last_epoch):
        # deltas are set to None
        plot_changes.plot_all(self.weights_in_time_input_hidden, self.q_hidden_means,
                                  self.lr_watch_input_hidden, None, True, self.arch,
                                  last_epoch, homeostatic=True)
        plot_changes.plot_all(self.weights_in_time_hidden_output, self.q_output_means,
                                  self.lr_watch_hidden_output, None, False, self.arch,
                                  last_epoch, homeostatic=True)

