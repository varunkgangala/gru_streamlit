import numpy as np

# Loss Functions
class Loss:
    def loss(self, y_pred, y_true):
        raise NotImplementedError
        
    def gradient(self, y_pred, y_true):
        raise NotImplementedError


class MSE(Loss):
    def loss(self, y_pred, y_true):
        return np.mean((y_pred - y_true) ** 2)
        
    def gradient(self, y_pred, y_true):
        return 2.0 * (y_pred - y_true) / y_true.size


class BCE(Loss):
    def loss(self, y_pred, y_true):
        y_pred = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
        return -np.mean(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))
        
    def gradient(self, y_pred, y_true):
        y_pred = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
        return ((y_pred - y_true) / (y_pred * (1.0 - y_pred))) / y_true.size


class CCE(Loss):
    def loss(self, y_pred, y_true):
        y_pred = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
        return -np.sum(y_true * np.log(y_pred)) / len(y_true)
        
    def gradient(self, y_pred, y_true):
        y_pred = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
        return (-y_true / y_pred) / len(y_true)


class Sequential:
    def __init__(self, layers=None):
        self.layers = [] if layers is None else layers
        self.loss_fn = None
        self.optimizer = None

    def add(self, layer):
        self.layers.append(layer)

    def compile(self, loss_fn, optimizer):
        self.loss_fn = loss_fn
        self.optimizer = optimizer

    def forward(self, X):
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, loss_gradient, reg_lambda=0.0, max_norm=5.0):
        """
        Backward pass carrying out BPTT and clipping gradients.
        """
        grad = loss_gradient
        for layer in reversed(self.layers):
            grad = layer.backward(grad, reg_lambda)
            
        # Perform gradient clipping to avoid exploding gradients in GRU/recurrent cells
        if max_norm > 0:
            for layer in self.layers:
                if hasattr(layer, 'weights') and layer.weights is not None:
                    np.clip(layer.dweights, -max_norm, max_norm, out=layer.dweights)
                    np.clip(layer.dbiases, -max_norm, max_norm, out=layer.dbiases)
                    
        return grad

    def get_l2_loss(self, reg_lambda):
        if reg_lambda <= 0:
            return 0.0
        l2_sum = 0.0
        for layer in self.layers:
            if hasattr(layer, 'weights') and layer.weights is not None:
                l2_sum += np.sum(layer.weights ** 2)
        return 0.5 * reg_lambda * l2_sum

    def fit_generator(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32, reg_lambda=0.0, metric_fn=None):
        """
        Train the model using a generator pattern for live monitoring.
        Yields a dictionary containing training stats at the end of each epoch.
        """
        num_samples = X_train.shape[0]
        
        for epoch in range(1, epochs + 1):
            # Shuffle sequence samples
            indices = np.arange(num_samples)
            np.random.shuffle(indices)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            epoch_loss = 0.0
            num_batches = int(np.ceil(num_samples / batch_size))
            
            for b in range(num_batches):
                start_idx = b * batch_size
                end_idx = min(start_idx + batch_size, num_samples)
                
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]
                
                # 1. Forward Pass
                y_pred = self.forward(X_batch)
                
                # 2. Compute Loss & Gradients
                loss_val = self.loss_fn.loss(y_pred, y_batch)
                epoch_loss += loss_val * (end_idx - start_idx)
                
                loss_grad = self.loss_fn.gradient(y_pred, y_batch)
                
                # 3. Backward Pass (with gradient clipping max_norm=5.0)
                self.backward(loss_grad, reg_lambda, max_norm=5.0)
                
                # 4. Optimize
                self.optimizer.update(self.layers)
                
            # Compute average training loss
            train_loss = (epoch_loss / num_samples) + self.get_l2_loss(reg_lambda)
            
            # Predict full sets
            train_preds = self.forward(X_train)
            val_preds = self.forward(X_val)
            
            val_loss = self.loss_fn.loss(val_preds, y_val) + self.get_l2_loss(reg_lambda)
            
            train_metric = metric_fn(train_preds, y_train) if metric_fn else None
            val_metric = metric_fn(val_preds, y_val) if metric_fn else None
            
            yield {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_metric": train_metric,
                "val_metric": val_metric
            }
