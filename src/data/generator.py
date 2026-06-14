import numpy as np
from sklearn.model_selection import train_test_split

def generate_wave_data(wave_type="Sine", seq_len=10, n_samples=400, noise=0.05, test_size=0.2, random_state=42):
    """
    Generates time-series wave data (Sine, Cosine, Triangle) sliced into sequence windows.
    """
    np.random.seed(random_state)
    
    total_points = n_samples + seq_len + 50
    t = np.linspace(0, 8 * np.pi, total_points)
    
    if wave_type == "Sine":
        signal = np.sin(t)
    elif wave_type == "Cosine":
        signal = np.cos(t)
    elif wave_type == "Triangle":
        signal = 2.0 * np.abs(2.0 * (t / (2.0 * np.pi) - np.floor(t / (2.0 * np.pi) + 0.5))) - 1.0
    else:
        raise ValueError(f"Unknown wave type: {wave_type}")
        
    if noise > 0:
        signal += np.random.normal(0, noise, signal.shape)
        
    X = []
    y = []
    for i in range(len(signal) - seq_len):
        X.append(signal[i : i + seq_len])
        y.append(signal[i + seq_len])
        
    X = np.array(X).reshape(-1, seq_len, 1)
    y = np.array(y).reshape(-1, 1)
    
    split_idx = int(len(X) * (1.0 - test_size))
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    X_train = X_train[:int(n_samples * (1.0 - test_size))]
    y_train = y_train[:int(n_samples * (1.0 - test_size))]
    X_test = X_test[:int(n_samples * test_size)]
    y_test = y_test[:int(n_samples * test_size)]
    
    return X_train, X_test, y_train, y_test

def generate_parity_data(seq_len=10, n_samples=400, test_size=0.2, random_state=42):
    """
    Generates binary sequence parity check dataset.
    """
    np.random.seed(random_state)
    
    X = np.random.randint(0, 2, (n_samples, seq_len, 1)).astype(float)
    
    sums = np.sum(X, axis=1).squeeze()
    y = (sums % 2).astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    y_train_oh = np.eye(2)[y_train]
    y_test_oh = np.eye(2)[y_test]
    
    return X_train, X_test, y_train_oh, y_test_oh, y_train, y_test
