import numpy as np
import pytest
from src.models.layers import GRU, Dense

def test_gru_forward_shape():
    # Batch=3, Sequence=5, Input=2, Hidden=4
    X = np.random.randn(3, 5, 2)
    
    # 1. return_sequences = True -> shape should be (3, 5, 4)
    gru_seq = GRU(input_size=2, hidden_size=4, return_sequences=True)
    out_seq = gru_seq.forward(X)
    assert out_seq.shape == (3, 5, 4)
    
    # 2. return_sequences = False -> shape should be (3, 4)
    gru_last = GRU(input_size=2, hidden_size=4, return_sequences=False)
    out_last = gru_last.forward(X)
    assert out_last.shape == (3, 4)

def test_gru_backward_shape():
    # Batch=2, Sequence=6, Input=3, Hidden=5
    X = np.random.randn(2, 6, 3)
    
    gru = GRU(input_size=3, hidden_size=5, return_sequences=False)
    out = gru.forward(X)
    assert out.shape == (2, 5)
    
    # Mock gradient dL/dOut of shape (2, 5)
    grad_out = np.random.randn(2, 5)
    dX = gru.backward(grad_out)
    
    assert dX.shape == X.shape
    assert gru.dweights.shape == (3 + 5, 3 * 5)
    assert gru.dbiases.shape == (1, 3 * 5)
