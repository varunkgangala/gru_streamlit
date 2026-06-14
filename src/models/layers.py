import numpy as np

class Layer:
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input_data):
        raise NotImplementedError

    def backward(self, output_gradient):
        raise NotImplementedError


class GRU(Layer):
    def __init__(self, input_size, hidden_size, return_sequences=False, init_method="xavier"):
        """
        Gated Recurrent Unit (GRU) Layer using unified weight matrices.
        
        Parameters:
        -----------
        input_size : int
            Number of input features per time step.
        hidden_size : int
            Number of GRU hidden units.
        return_sequences : bool
            If True, returns outputs for all time steps (shape: B, T, H).
            If False, returns output for only the last time step (shape: B, H).
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.return_sequences = return_sequences
        
        # Combined weights for gates (Update, Reset) and candidate states:
        # Update gate weights: weights[:, :hidden_size]
        # Reset gate weights: weights[:, hidden_size:2*hidden_size]
        # Candidate state weights: weights[:, 2*hidden_size:]
        # Weights shape: (input_size + hidden_size, 3 * hidden_size)
        # Biases shape: (1, 3 * hidden_size)
        param_input = input_size + hidden_size
        param_output = 3 * hidden_size
        
        if init_method == "he":
            limit = np.sqrt(2.0 / param_input)
        else: # xavier
            limit = np.sqrt(6.0 / (param_input + hidden_size))
            
        self.weights = np.random.uniform(-limit, limit, (param_input, param_output))
        self.biases = np.zeros((1, param_output))
        
        # Gradients
        self.dweights = None
        self.dbiases = None
        
        # Saved state snapshots for BPTT
        self.h = None
        self.z_concat = None
        self.z_gates = None
        self.r_gates = None
        self.h_r_prev = None
        self.h_tilde = None
        self.h_init = None

    def forward(self, input_data):
        """
        Input shape: (B, T, I)
        Output shape: (B, T, H) if return_sequences=True, else (B, H)
        """
        self.input = input_data
        B, T, I = input_data.shape
        H = self.hidden_size
        
        # Allocate state histories
        self.h = np.zeros((B, T, H))
        self.z_concat = np.zeros((B, T, I + H))
        self.z_gates = np.zeros((B, T, H))
        self.r_gates = np.zeros((B, T, H))
        self.h_r_prev = np.zeros((B, T, H))
        self.h_tilde = np.zeros((B, T, H))
        
        # Initial states (t = -1) are zeros
        self.h_init = np.zeros((B, H))
        
        # Loop through time steps
        for t in range(T):
            h_prev = self.h[:, t-1, :] if t > 0 else self.h_init
            
            # Concatenate input and previous hidden state: shape (B, I + H)
            z_concat_t = np.hstack([input_data[:, t, :], h_prev])
            self.z_concat[:, t, :] = z_concat_t
            
            # Combined update/reset gates pre-activations: shape (B, 2*H)
            A_t = np.dot(z_concat_t, self.weights[:, :2*H]) + self.biases[:, :2*H]
            
            a_z = A_t[:, :H]
            a_r = A_t[:, H:2*H]
            
            # Apply activations
            z_t = 1.0 / (1.0 + np.exp(-np.clip(a_z, -500, 500)))
            r_t = 1.0 / (1.0 + np.exp(-np.clip(a_r, -500, 500)))
            
            self.z_gates[:, t, :] = z_t
            self.r_gates[:, t, :] = r_t
            
            # Gated memory context
            h_r_prev_t = r_t * h_prev
            self.h_r_prev[:, t, :] = h_r_prev_t
            
            # Candidate hidden state calculation
            W_cand_x = self.weights[:I, 2*H:]
            W_cand_h = self.weights[I:, 2*H:]
            b_h = self.biases[:, 2*H:]
            
            a_h = np.dot(input_data[:, t, :], W_cand_x) + np.dot(h_r_prev_t, W_cand_h) + b_h
            h_tilde_t = np.tanh(a_h)
            self.h_tilde[:, t, :] = h_tilde_t
            
            # Update state equations
            self.h[:, t, :] = z_t * h_prev + (1.0 - z_t) * h_tilde_t
            
        if self.return_sequences:
            return self.h
        else:
            return self.h[:, -1, :]

    def backward(self, output_gradient, reg_lambda=0.0):
        """
        GRU Backpropagation Through Time (BPTT).
        """
        B, T, I = self.input.shape
        H = self.hidden_size
        
        # Initialize incoming hidden gradients
        if self.return_sequences:
            dh = output_gradient.copy()
        else:
            dh = np.zeros((B, T, H))
            dh[:, -1, :] = output_gradient
            
        self.dweights = np.zeros_like(self.weights)
        self.dbiases = np.zeros_like(self.biases)
        
        dX = np.zeros_like(self.input)
        dh_next = np.zeros((B, H))
        
        W_cand_x = self.weights[:I, 2*H:]
        W_cand_h = self.weights[I:, 2*H:]
        W_gate = self.weights[:, :2*H]
        
        # Loop backwards through sequence steps
        for t in reversed(range(T)):
            dh_total = dh[:, t, :] + dh_next
            
            h_prev = self.h[:, t-1, :] if t > 0 else self.h_init
            z_t = self.z_gates[:, t, :]
            r_t = self.r_gates[:, t, :]
            h_tilde = self.h_tilde[:, t, :]
            h_r_prev_t = self.h_r_prev[:, t, :]
            
            # Gradients from linear combination: h_t = z_t * h_prev + (1 - z_t) * h_tilde
            dz_t = dh_total * (h_prev - h_tilde)
            dh_tilde_t = dh_total * (1.0 - z_t)
            dh_prev_1 = dh_total * z_t
            
            # Candidate tanh activation gradient
            da_h = dh_tilde_t * (1.0 - h_tilde ** 2)
            
            # Linear mappings gradients in candidate calculations
            dx_t_1 = np.dot(da_h, W_cand_x.T)
            dh_r_prev_t = np.dot(da_h, W_cand_h.T)
            
            self.dweights[:I, 2*H:] += np.dot(self.input[:, t, :].T, da_h)
            self.dweights[I:, 2*H:] += np.dot(h_r_prev_t.T, da_h)
            self.dbiases[:, 2*H:] += np.sum(da_h, axis=0, keepdims=True)
            
            # Reset gate multiplications gradients
            dr_t = dh_r_prev_t * h_prev
            dh_prev_2 = dh_r_prev_t * r_t
            
            # Sigmoid activation gradients for gates
            da_r = dr_t * r_t * (1.0 - r_t)
            da_z = dz_t * z_t * (1.0 - z_t)
            
            # Gate weight mapping gradients
            dA_gates = np.hstack([da_z, da_r])
            z_concat_t = self.z_concat[:, t, :]
            self.dweights[:, :2*H] += np.dot(z_concat_t.T, dA_gates)
            self.dbiases[:, :2*H] += np.sum(dA_gates, axis=0, keepdims=True)
            
            # Backward through concatenation to inputs and previous states
            dz_concat_t = np.dot(dA_gates, W_gate.T)
            dx_t_2 = dz_concat_t[:, :I]
            dh_prev_3 = dz_concat_t[:, I:]
            
            dX[:, t, :] = dx_t_1 + dx_t_2
            dh_next = dh_prev_1 + dh_prev_2 + dh_prev_3
            
        if reg_lambda > 0:
            self.dweights += reg_lambda * self.weights
            
        return dX


class Dense(Layer):
    def __init__(self, input_size, output_size, init_method="he"):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        
        if init_method == "he":
            self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        elif init_method == "xavier":
            self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / (input_size + output_size))
        else:
            self.weights = np.random.randn(input_size, output_size) * 0.1
            
        self.biases = np.zeros((1, output_size))
        self.dweights = None
        self.dbiases = None

    def forward(self, input_data):
        self.input = input_data
        self.output = np.dot(input_data, self.weights) + self.biases
        return self.output

    def backward(self, output_gradient, reg_lambda=0.0):
        self.dweights = np.dot(self.input.T, output_gradient)
        self.dbiases = np.sum(output_gradient, axis=0, keepdims=True)
        
        if reg_lambda > 0:
            self.dweights += reg_lambda * self.weights
            
        return np.dot(output_gradient, self.weights.T)


class ReLU(Layer):
    def forward(self, input_data):
        self.input = input_data
        self.output = np.maximum(0, input_data)
        return self.output

    def backward(self, output_gradient, reg_lambda=0.0):
        return output_gradient * (self.input > 0)


class Sigmoid(Layer):
    def forward(self, input_data):
        self.input = input_data
        clipped = np.clip(input_data, -500, 500)
        self.output = 1.0 / (1.0 + np.exp(-clipped))
        return self.output

    def backward(self, output_gradient, reg_lambda=0.0):
        return output_gradient * self.output * (1.0 - self.output)


class Tanh(Layer):
    def forward(self, input_data):
        self.input = input_data
        self.output = np.tanh(input_data)
        return self.output

    def backward(self, output_gradient, reg_lambda=0.0):
        return output_gradient * (1.0 - self.output ** 2)


class Softmax(Layer):
    def forward(self, input_data):
        self.input = input_data
        shifted = input_data - np.max(input_data, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        self.output = exps / np.sum(exps, axis=-1, keepdims=True)
        return self.output

    def backward(self, output_gradient, reg_lambda=0.0):
        sum_grad_out_s = np.sum(output_gradient * self.output, axis=-1, keepdims=True)
        return self.output * (output_gradient - sum_grad_out_s)


class Linear(Layer):
    def forward(self, input_data):
        self.input = input_data
        self.output = input_data
        return self.output

    def backward(self, output_gradient, reg_lambda=0.0):
        return output_gradient
