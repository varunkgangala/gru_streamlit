# Gated Recurrent Unit (GRU) Playground Dashboard

An interactive, production-grade Streamlit playground to design, train, and visualize a Gated Recurrent Unit (GRU) network built completely from scratch using NumPy.

## Features

- Custom GRU Engine: Forward and backward pass via Backpropagation Through Time (BPTT) implemented in pure NumPy.
- Interactive Dashboard: Real-time visual monitoring of loss and performance metrics during model training.
- Sequence Tasks: Supported for both continuous wave forecasting (Sine, Cosine, Triangle) and binary stream sequence parity classification.
- Recurrent Dynamics Explorer: Extract and analyze the internal gated states (update and reset gates) and visualize 2D hidden state trajectories (phase portraits) to see limit cycles.

## Project Structure

- app.py: Streamlit application entrypoint.
- requirements.txt: Configuration of python dependencies.
- src/data/generator.py: Wave generators and parity classification sequence builders.
- src/models/layers.py: Core GRU recurrent cell, Dense linear layer, and activation layers (Tanh, Sigmoid, Softmax, ReLU, Linear).
- src/models/network.py: Sequential container linking layers, managing loss functions, and running training iteration generators.
- src/models/optimizers.py: Adam and SGD optimization logic.
- src/utils/metrics.py: Code for MSE, MAE, R-squared, accuracy, precision, recall, and confusion matrix calculations.
- src/utils/visualization.py: Plot generators for training curves, time-series forecasting overlay, autoregressive future extrapolation, and phase portraits.
- tests/test_layers.py: Tests for hidden states, shapes, and BPTT math gradients.
- tests/test_network.py: Tests for sequence forecasting convergence.

## Running the Project

1. Install dependencies:
   pip install -r requirements.txt

2. Run the application:
   streamlit run app.py

3. Run the tests:
   python -m pytest tests/
