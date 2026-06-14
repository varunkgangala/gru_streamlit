import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def style_plots():
    """
    Apply modern dark dashboard styling.
    """
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        'figure.facecolor': '#0E1117',
        'axes.facecolor': '#0E1117',
        'text.color': '#FAFAFA',
        'axes.labelcolor': '#FAFAFA',
        'xtick.color': '#FAFAFA',
        'ytick.color': '#FAFAFA',
        'axes.edgecolor': '#31333F',
        'grid.color': '#262730',
        'font.size': 10
    })

def plot_forecast(y_true, y_pred, title="Wave Forecasting"):
    """
    Plots true values vs model predictions for time series.
    """
    style_plots()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    
    indices = np.arange(len(y_true))
    ax.plot(indices, y_true, color='#00C0F2', label='Ground Truth', linewidth=2)
    ax.plot(indices, y_pred, color='#00F260', label='GRU Predictions', linewidth=2, linestyle='--')
    
    ax.set_title(title, color='#FAFAFA', pad=15)
    ax.set_xlabel("Time Steps", color='#FAFAFA')
    ax.set_ylabel("Amplitude", color='#FAFAFA')
    
    legend = ax.legend(facecolor='#1E2028', edgecolor='#31333F')
    plt.setp(legend.get_texts(), color='#FAFAFA')
    
    ax.tick_params(colors='#FAFAFA')
    for spine in ax.spines.values():
        spine.set_color('#31333F')
        
    fig.tight_layout()
    return fig

def plot_extrapolation(model, starting_seq, true_future, title="Future Auto-regressive Forecasting"):
    """
    Forecasts future time-series values recursively:
    Uses the model's prediction at step t as input for step t+1.
    """
    style_plots()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    
    seq_len = starting_seq.shape[1]
    future_steps = len(true_future)
    
    curr_seq = starting_seq.copy()
    predictions = []
    
    for _ in range(future_steps):
        pred = model.forward(curr_seq)
        predictions.append(pred[0, 0])
        new_step = pred.reshape(1, 1, 1)
        curr_seq = np.concatenate([curr_seq[:, 1:, :], new_step], axis=1)
        
    predictions = np.array(predictions)
    
    history_indices = np.arange(-seq_len, 0)
    future_indices = np.arange(future_steps)
    
    ax.plot(history_indices, starting_seq[0, :, 0], color='#00C0F2', linewidth=2, label='Starting Input History')
    ax.plot(future_indices, true_future, color='#FAFAFA', linewidth=2, alpha=0.5, label='Actual Future Signal')
    ax.plot(future_indices, predictions, color='#FF4B4B', linewidth=2.5, linestyle='-', label='GRU Extrapolated Forecast')
    
    ax.axvline(x=0, color='#31333F', linestyle='--', alpha=0.7)
    
    ax.set_title(title, color='#FAFAFA', pad=15)
    ax.set_xlabel("Time Horizon (Steps)", color='#FAFAFA')
    ax.set_ylabel("Amplitude", color='#FAFAFA')
    
    legend = ax.legend(facecolor='#1E2028', edgecolor='#31333F')
    plt.setp(legend.get_texts(), color='#FAFAFA')
    
    ax.tick_params(colors='#FAFAFA')
    for spine in ax.spines.values():
        spine.set_color('#31333F')
        
    fig.tight_layout()
    return fig

def plot_hidden_trajectory(model, X_sample):
    """
    Extracts and visualizes the GRU cell's hidden states over a single sequence,
    plotting the trajectory of the first two hidden dimensions h_0 and h_1.
    """
    style_plots()
    fig, ax = plt.subplots(figsize=(6, 5))
    
    model.forward(X_sample)
    
    gru_layer = None
    for layer in model.layers:
        if hasattr(layer, 'h') and layer.h is not None:
            gru_layer = layer
            break
            
    if gru_layer is None or gru_layer.h is None:
        ax.axis('off')
        ax.text(0.5, 0.5, "GRU layer not found", ha='center', va='center', color='#FAFAFA')
        return fig
        
    h_states = gru_layer.h[0] # (seq_len, hidden_size)
    seq_len, hidden_size = h_states.shape
    
    if hidden_size < 2:
        t_indices = np.arange(seq_len)
        ax.plot(t_indices, h_states[:, 0], color='#00F260', marker='o', linewidth=2)
        ax.set_xlabel("Sequence Time Step", color='#FAFAFA')
        ax.set_ylabel("Hidden State h_0", color='#FAFAFA')
        ax.set_title("Hidden State over Time", color='#FAFAFA')
    else:
        h0 = h_states[:, 0]
        h1 = h_states[:, 1]
        
        ax.plot(h0, h1, color='#00F260', linestyle='-', linewidth=2, alpha=0.8, zorder=1)
        
        colors = plt.cm.plasma(np.linspace(0, 1, seq_len))
        scatter = ax.scatter(h0, h1, c=np.arange(seq_len), cmap="plasma", edgecolors='k', s=50, zorder=2)
        
        ax.text(h0[0], h1[0], " Start (t=0)", color='#FAFAFA', fontsize=9, fontweight='bold')
        ax.text(h0[-1], h1[-1], f" End (t={seq_len-1})", color='#FAFAFA', fontsize=9, fontweight='bold')
        
        ax.set_xlabel("Hidden State Dimension h_0", color='#FAFAFA')
        ax.set_ylabel("Hidden State Dimension h_1", color='#FAFAFA')
        ax.set_title("Recurrent Hidden State Phase Trajectory\n(Limit Cycle Memory)", color='#FAFAFA', pad=15)
        
        cbar = fig.colorbar(scatter, ax=ax, label="Sequence Time Index")
        cbar.ax.yaxis.set_tick_params(color='#FAFAFA')
        plt.setp(cbar.ax.get_yticklabels(), color='#FAFAFA')
        cbar.set_label("Sequence Time Index", color='#FAFAFA')
        
    ax.tick_params(colors='#FAFAFA')
    for spine in ax.spines.values():
        spine.set_color('#31333F')
        
    fig.tight_layout()
    return fig

def plot_training_curves(history, metric_name="Accuracy"):
    """
    Plots loss and metric training curves.
    """
    style_plots()
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    
    # Loss
    ax1.plot(epochs, history["train_loss"], color='#00C0F2', linewidth=2, label='Train Loss')
    ax1.plot(epochs, history["val_loss"], color='#FF4B4B', linewidth=2, linestyle='--', label='Val Loss')
    ax1.set_title("Loss Curve", pad=10)
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(facecolor='#0E1117', edgecolor='#31333F')
    
    # Metric
    if history["train_metric"] and history["train_metric"][0] is not None:
        ax2.plot(epochs, history["train_metric"], color='#00F260', linewidth=2, label=f'Train {metric_name}')
        ax2.plot(epochs, history["val_metric"], color='#FFB900', linewidth=2, linestyle='--', label=f'Val {metric_name}')
        ax2.set_title(f"{metric_name} Curve", pad=10)
        ax2.set_xlabel("Epochs")
        ax2.set_ylabel(metric_name)
        ax2.legend(facecolor='#0E1117', edgecolor='#31333F')
    else:
        ax2.axis('off')
        
    fig.tight_layout()
    return fig
