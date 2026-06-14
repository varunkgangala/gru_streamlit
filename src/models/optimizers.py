import numpy as np

class Optimizer:
    def update(self, layers):
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, lr=0.01, momentum=0.9):
        """
        Stochastic Gradient Descent optimizer with momentum, supporting standard and recurrent weight parameters.
        """
        self.lr = lr
        self.momentum = momentum

    def update(self, layers):
        for layer in layers:
            # Check for weight/bias parameter attributes (compatible with both recurrent and Dense)
            if hasattr(layer, 'weights') and layer.weights is not None:
                if not hasattr(layer, 'v_w') or layer.v_w is None:
                    layer.v_w = np.zeros_like(layer.weights)
                if not hasattr(layer, 'v_b') or layer.v_b is None:
                    layer.v_b = np.zeros_like(layer.biases)

                # Update velocities: v = momentum * v - lr * grad
                layer.v_w = self.momentum * layer.v_w - self.lr * layer.dweights
                layer.v_b = self.momentum * layer.v_b - self.lr * layer.dbiases

                # Apply updates
                layer.weights += layer.v_w
                layer.biases += layer.v_b


class Adam(Optimizer):
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        """
        Adam optimizer supporting standard and recurrent weight parameters.
        """
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t = 0  # Time step

    def update(self, layers):
        self.t += 1
        beta1_t = self.beta1 ** self.t
        beta2_t = self.beta2 ** self.t
        
        for layer in layers:
            if hasattr(layer, 'weights') and layer.weights is not None:
                if not hasattr(layer, 'm_w') or layer.m_w is None:
                    layer.m_w = np.zeros_like(layer.weights)
                    layer.v_w = np.zeros_like(layer.weights)
                if not hasattr(layer, 'm_b') or layer.m_b is None:
                    layer.m_b = np.zeros_like(layer.biases)
                    layer.v_b = np.zeros_like(layer.biases)

                # First moment estimates: m = beta1 * m + (1 - beta1) * grad
                layer.m_w = self.beta1 * layer.m_w + (1 - self.beta1) * layer.dweights
                layer.m_b = self.beta1 * layer.m_b + (1 - self.beta1) * layer.dbiases

                # Second moment estimates: v = beta2 * v + (1 - beta2) * (grad^2)
                layer.v_w = self.beta2 * layer.v_w + (1 - self.beta2) * (layer.dweights ** 2)
                layer.v_b = self.beta2 * layer.v_b + (1 - self.beta2) * (layer.dbiases ** 2)

                # Bias corrections
                m_w_corrected = layer.m_w / (1.0 - beta1_t)
                m_b_corrected = layer.m_b / (1.0 - beta1_t)
                v_w_corrected = layer.v_w / (1.0 - beta2_t)
                v_b_corrected = layer.v_b / (1.0 - beta2_t)

                # Apply updates
                layer.weights -= self.lr * m_w_corrected / (np.sqrt(v_w_corrected) + self.epsilon)
                layer.biases -= self.lr * m_b_corrected / (np.sqrt(v_b_corrected) + self.epsilon)
