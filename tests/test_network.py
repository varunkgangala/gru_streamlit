import numpy as np
import pytest
from src.data.generator import generate_wave_data
from src.models.layers import GRU, Dense, Linear
from src.models.optimizers import Adam
from src.models.network import Sequential, MSE

def test_gru_convergence_mock_sine():
    """
    Integration test: trains a simple GRU sequence forecaster on a small sine wave
    dataset to verify training stability and loss reduction.
    """
    np.random.seed(42)
    
    # Generate small wave dataset (20 samples)
    X_train, X_test, y_train, y_test = generate_wave_data(
        wave_type="Sine",
        seq_len=8,
        n_samples=20,
        noise=0.01,
        test_size=0.2,
        random_state=42
    )
    
    # Simple GRU sequence model: Input(1x8x1) -> GRU(4) -> Dense(1) -> Linear
    model = Sequential([
        GRU(input_size=1, hidden_size=4, return_sequences=False, init_method="xavier"),
        Dense(input_size=4, output_size=1, init_method="xavier"),
        Linear()
    ])
    
    opt = Adam(lr=0.02)
    loss_fn = MSE()
    model.compile(loss_fn, opt)
    
    # Train for 5 epochs
    fit_gen = model.fit_generator(
        X_train, y_train,
        X_test, y_test,
        epochs=5,
        batch_size=4,
        reg_lambda=0.0
    )
    
    losses = []
    for epoch_data in fit_gen:
        losses.append(epoch_data["train_loss"])
        
    # Verify training loss is not NaN or infinite
    assert not np.isnan(losses[-1])
    assert not np.isinf(losses[-1])
    
    # Verify loss decreases between first and last epochs
    assert losses[-1] < losses[0]
