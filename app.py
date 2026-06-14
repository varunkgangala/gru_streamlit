import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Import modules from src
from src.data.generator import generate_wave_data, generate_parity_data
from src.models.layers import Dense, GRU, Tanh, Sigmoid, Softmax, Linear, ReLU
from src.models.optimizers import SGD, Adam
from src.models.network import Sequential, MSE, BCE, CCE
from src.utils.metrics import (
    calculate_accuracy, 
    calculate_forecasting_metrics, 
    classification_report_metrics, 
    confusion_matrix
)
from src.utils.visualization import (
    plot_forecast, 
    plot_extrapolation, 
    plot_hidden_trajectory, 
    plot_training_curves
)

# Page Configuration (No emojis used)
st.set_page_config(
    page_title="GRU Playground Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Styling
st.markdown("""
<style>
    .reportview-container {
        background-color: #0E1117;
    }
    .metric-card {
        background-color: #1A1C23;
        border: 1px solid #31333F;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #1E2028;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        color: #FAFAFA;
        border: 1px solid #31333F;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0E1117;
        border-bottom: 2px solid #00F260;
    }
</style>
""", unsafe_allow_html=True)

st.title("Gated Recurrent Unit (GRU) Playground Dashboard")
st.markdown("Design, train, and visualize a GRU Recurrent Neural Network in real-time. Analyze memory gates and orbits in state space.")

# ---------------- SIDEBAR ----------------
st.sidebar.header("GRU Settings")

# 1. Task Selection
task = st.sidebar.selectbox("Select Sequence Task", ["Forecasting", "Parity Classification"])

# 2. Dataset Settings
st.sidebar.subheader("Sequence Settings")
seq_len = st.sidebar.slider("Sequence length (T)", 5, 20, 10, step=1)

if task == "Forecasting":
    dataset_type = st.sidebar.selectbox("Wave Signal Type", ["Sine", "Cosine", "Triangle"])
    noise = st.sidebar.slider("Wave Noise Level", 0.0, 0.3, 0.02, step=0.01)
    num_classes = 1
else:
    dataset_type = "Parity Stream"
    noise = 0.0
    num_classes = 2

n_samples = st.sidebar.slider("Number of Sequence Samples", 100, 1000, 400, step=50)
test_split = st.sidebar.slider("Test Split Size", 0.1, 0.4, 0.2, step=0.05)
random_seed = st.sidebar.number_input("Random Seed", value=42, step=1)

# 3. Model Architecture Setup
st.sidebar.subheader("GRU Architecture")
hidden_dim = st.sidebar.slider("GRU Hidden State Size (H)", 2, 16, 8, step=1)

# 4. Hyperparameters
st.sidebar.subheader("Training Hyperparameters")
optimizer_choice = st.sidebar.selectbox("Optimizer", ["Adam", "SGD"])
lr = st.sidebar.number_input("Learning Rate", min_value=0.0001, max_value=2.0, value=0.01, format="%.4f")
epochs = st.sidebar.slider("Epochs", 10, 500, 120, step=10)
batch_size = st.sidebar.selectbox("Batch Size", [16, 32, 64, 128])
reg_lambda = st.sidebar.slider("L2 Regularization (lambda)", 0.0, 0.1, 0.0, step=0.001, format="%.4f")

# Initialize Session States
if "model" not in st.session_state:
    st.session_state.model = None
if "history" not in st.session_state:
    st.session_state.history = None
if "is_trained" not in st.session_state:
    st.session_state.is_trained = False
if "dataset" not in st.session_state:
    st.session_state.dataset = None

# Refresh dataset if configurations change
data_hash = f"{task}_{dataset_type}_{seq_len}_{n_samples}_{noise}_{test_split}_{random_seed}"
if "data_hash" not in st.session_state or st.session_state.data_hash != data_hash:
    st.session_state.data_hash = data_hash
    st.session_state.is_trained = False
    st.session_state.history = None
    
    if task == "Forecasting":
        X_train, X_test, y_train, y_test = generate_wave_data(
            wave_type=dataset_type,
            seq_len=seq_len,
            n_samples=n_samples,
            noise=noise,
            test_size=test_split,
            random_state=random_seed
        )
        st.session_state.dataset = (X_train, X_test, y_train, y_test, None, None)
    else:
        X_train, X_test, y_train_oh, y_test_oh, y_train_labels, y_test_labels = generate_parity_data(
            seq_len=seq_len,
            n_samples=n_samples,
            test_size=test_split,
            random_state=random_seed
        )
        st.session_state.dataset = (X_train, X_test, y_train_oh, y_test_oh, y_train_labels, y_test_labels)

# Unpack dataset
X_train, X_test, y_train_loss, y_test_loss, y_train_labels, y_test_labels = st.session_state.dataset

# Tabs setup (No emojis in tab headers)
tab1, tab2, tab3, tab4 = st.tabs([
    "Sequence Explorer", 
    "Model Training", 
    "Performance Evaluation", 
    "Recurrent Dynamics"
])

# ---------------- TAB 1: SEQUENCE EXPLORER ----------------
with tab1:
    st.header("Sequence Data Exploration")
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if task == "Forecasting":
            st.subheader("Continuous Wave Signal (Split Boundary)")
            # Plot wave signal
            fig, ax = plt.subplots(figsize=(6, 4))
            fig.patch.set_facecolor('#0E1117')
            ax.set_facecolor('#0E1117')
            ax.grid(color='#262730', linestyle='--')
            
            # Combine back chronologically for visual trend plot
            train_len = len(y_train_loss)
            test_len = len(y_test_loss)
            total_points = train_len + test_len
            
            ax.plot(np.arange(train_len), y_train_loss.squeeze(), color='#00C0F2', label='Train Region')
            ax.plot(np.arange(train_len, total_points), y_test_loss.squeeze(), color='#FF4B4B', label='Test Region')
            
            ax.tick_params(colors='#FAFAFA')
            ax.set_xlabel("Time Indexes", color='#FAFAFA')
            ax.set_ylabel("Signal Amplitude", color='#FAFAFA')
            legend = ax.legend(facecolor='#1E2028', edgecolor='#31333F')
            plt.setp(legend.get_texts(), color='#FAFAFA')
            for spine in ax.spines.values():
                spine.set_color('#31333F')
                
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.subheader("Random Binary Streams")
            st.write("Below are samples of 0s and 1s input streams showing how the label tracks whether the sum of the stream is odd (1) or even (0).")
            # Build preview table
            preview_rows = []
            for idx in range(min(5, len(X_train))):
                stream_str = " -> ".join([str(int(X_train[idx, t, 0])) for t in range(seq_len)])
                parity_label = "Odd (1)" if y_train_labels[idx] == 1 else "Even (0)"
                preview_rows.append({
                    "Sample Index": idx + 1,
                    "Binary Sequence Stream": stream_str,
                    "Sum of Ones": int(np.sum(X_train[idx])),
                    "Parity Label": parity_label
                })
            st.table(preview_rows)
            
    with col2:
        st.subheader("Signal Configuration")
        st.write(f"Task type: {task}")
        st.write(f"Sequence Length (T): {seq_len} steps")
        st.write(f"Input Size: 1 feature per step")
        st.write(f"Training samples: {len(X_train)}")
        st.write(f"Test samples: {len(X_test)}")
        
        st.subheader("Raw Sample Window Preview")
        st.write(f"Feature tensor shape: {X_train.shape}")
        st.write(f"Target tensor shape: {y_train_loss.shape}")
        
        # Show single rolling window
        sample_win_df = pd.DataFrame({
            "Sequence Index (t)": [f"t-{seq_len - j - 1}" for j in range(seq_len)],
            "Value": X_train[0, :, 0]
        })
        st.write("Feature Window (X[0]):")
        st.dataframe(sample_win_df, use_container_width=True)
        st.write(f"Target Value (Y[0]): {y_train_loss[0, 0]:.4f}")

# ---------------- TAB 2: MODEL TRAINING ----------------
with tab2:
    st.header("Interactive GRU Training")
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("Control Panel")
        start_btn = st.button("Train GRU Network", type="primary", use_container_width=True)
        
        st.markdown(f"""
        **GRU Architecture**:
        * Input Layer: 1 node
        * Recurrent Layer: GRU ({hidden_dim} nodes)
        * Dense Layer: 1 Output node (regression) or 2 nodes (classification)
        * Activation: { 'Softmax' if task == 'Parity Classification' else 'Linear' }
        * Optimizer: {optimizer_choice}
        * Learning Rate: {lr}
        * Gradient Clipping: Capped at plus-minus 5.0
        """)
        
    with col2:
        st.subheader("Live Training Dashboard")
        
        metrics_container = st.empty()
        progress_bar = st.empty()
        chart_placeholder = st.empty()
        
        if start_btn:
            # 1. Compile sequential GRU model
            model = Sequential([
                GRU(input_size=1, hidden_size=hidden_dim, return_sequences=False, init_method="xavier")
            ])
            
            if task == "Forecasting":
                model.add(Dense(input_size=hidden_dim, output_size=1, init_method="xavier"))
                model.add(Linear())
                loss_fn = MSE()
                metric_name = "R-squared"
                
                # Metric calculation function
                def r2_metric(y_pred, y_true):
                    return calculate_forecasting_metrics(y_pred, y_true)["R2-Score"]
                metric_fn = r2_metric
            else:
                model.add(Dense(input_size=hidden_dim, output_size=2, init_method="xavier"))
                model.add(Softmax())
                loss_fn = CCE()
                metric_name = "Accuracy"
                metric_fn = calculate_accuracy
                
            # Compile Optimizer
            if optimizer_choice == "Adam":
                opt = Adam(lr=lr)
            else:
                opt = SGD(lr=lr, momentum=0.9)
                
            model.compile(loss_fn=loss_fn, optimizer=opt)
            st.session_state.model = model
            
            # Reset history
            st.session_state.history = {
                "train_loss": [], "val_loss": [],
                "train_metric": [], "val_metric": []
            }
            
            # Setup fit generator
            fit_gen = model.fit_generator(
                X_train, y_train_loss,
                X_test, y_test_loss,
                epochs=epochs,
                batch_size=batch_size,
                reg_lambda=reg_lambda,
                metric_fn=metric_fn
            )
            
            for epoch_data in fit_gen:
                curr_epoch = epoch_data["epoch"]
                
                # Save to history
                st.session_state.history["train_loss"].append(epoch_data["train_loss"])
                st.session_state.history["val_loss"].append(epoch_data["val_loss"])
                st.session_state.history["train_metric"].append(epoch_data["train_metric"])
                st.session_state.history["val_metric"].append(epoch_data["val_metric"])
                
                progress_bar.progress(curr_epoch / epochs)
                
                # Update metrics panel
                with metrics_container.container():
                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        st.metric("Epoch", f"{curr_epoch}/{epochs}")
                    with c2:
                        st.metric("Train Loss", f"{epoch_data['train_loss']:.4f}")
                    with c3:
                        st.metric("Val Loss", f"{epoch_data['val_loss']:.4f}")
                    with c4:
                        st.metric(f"Val {metric_name}", f"{epoch_data['val_metric']:.4f}")
                        
                # Update training curves (every 4 epochs for optimization)
                if curr_epoch % 4 == 0 or curr_epoch == epochs or curr_epoch == 1:
                    with chart_placeholder.container():
                        fig_curves = plot_training_curves(st.session_state.history, metric_name)
                        st.pyplot(fig_curves)
                        plt.close(fig_curves)
                        
            st.session_state.is_trained = True
            st.success("GRU network training completed successfully.")
            
        elif st.session_state.is_trained and st.session_state.model is not None:
            # Recreate cached training interface
            history = st.session_state.history
            metric_name = "R-squared" if task == "Forecasting" else "Accuracy"
            
            with metrics_container.container():
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("Epoch", f"{epochs}/{epochs}")
                with c2:
                    st.metric("Train Loss", f"{history['train_loss'][-1]:.4f}")
                with c3:
                    st.metric("Val Loss", f"{history['val_loss'][-1]:.4f}")
                with c4:
                    st.metric(f"Val {metric_name}", f"{history['val_metric'][-1]:.4f}")
                    
            with chart_placeholder.container():
                fig_curves = plot_training_curves(history, metric_name)
                st.pyplot(fig_curves)
                plt.close(fig_curves)
        else:
            st.info("GRU compiled. Click Train GRU Network to begin.")

# ---------------- TAB 3: PERFORMANCE EVALUATION ----------------
with tab3:
    st.header("Model Evaluation Breakdown")
    
    if st.session_state.is_trained and st.session_state.model is not None:
        model = st.session_state.model
        
        # Predictions
        train_preds = model.forward(X_train)
        test_preds = model.forward(X_test)
        
        if task == "Forecasting":
            # Metrics
            train_metrics = calculate_forecasting_metrics(train_preds, y_train_loss)
            test_metrics = calculate_forecasting_metrics(test_preds, y_test_loss)
            
            col_tbl1, col_tbl2 = st.columns(2)
            with col_tbl1:
                st.subheader("Training Forecasting Metrics")
                st.markdown(f"""
                - **Coefficient of Determination (R-squared)**: `{train_metrics['R2-Score']:.4f}`
                - **Mean Squared Error (MSE)**: `{train_metrics['MSE']:.5f}`
                - **Mean Absolute Error (MAE)**: `{train_metrics['MAE']:.5f}`
                """)
            with col_tbl2:
                st.subheader("Test/Validation Forecasting Metrics")
                st.markdown(f"""
                - **Coefficient of Determination (R-squared)**: `{test_metrics['R2-Score']:.4f}`
                - **Mean Squared Error (MSE)**: `{test_metrics['MSE']:.5f}`
                - **Mean Absolute Error (MAE)**: `{test_metrics['MAE']:.5f}`
                """)
                
            # Plot forecasting fit on test set
            st.subheader("One-Step-Ahead Forecast Overlay")
            fig_fc = plot_forecast(y_test_loss, test_preds, "Wave Forecasting Predictions (Test Set)")
            st.pyplot(fig_fc)
            plt.close(fig_fc)
            
            # FUTURE EXTRAPOLATION
            st.subheader("Auto-Regressive Future Wave Generator")
            st.write("This simulation tests the model's sequence memory: we feed a starting sequence of actual data, predict the next step, roll the prediction back in as input, and forecast recursively into the future. A model that has learned the wave structure will extrapolate clean harmonic waveforms.")
            
            col_ext1, col_ext2 = st.columns([1, 4])
            with col_ext1:
                horizon = st.slider("Extrapolation Steps", 15, 60, 30)
                start_idx = st.slider("Starting Test Index", 0, len(X_test) - horizon - 2, 0)
                
            with col_ext2:
                starting_seq = X_test[start_idx : start_idx + 1]
                true_future = y_test_loss[start_idx : start_idx + horizon]
                
                fig_ext = plot_extrapolation(model, starting_seq, true_future, f"Auto-regressive Future Extrapolation ({horizon} steps)")
                st.pyplot(fig_ext)
                plt.close(fig_ext)
                
        else:
            # Parity check metrics
            train_results = classification_report_metrics(train_preds, y_train_loss, y_train_labels)
            test_results = classification_report_metrics(test_preds, y_test_loss, y_test_labels)
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Training Sequence Parity Metrics")
                st.markdown(f"""
                - **Accuracy**: `{train_results['Accuracy']:.2%}`
                - **Precision**: `{train_results['Precision']:.4f}`
                - **Recall**: `{train_results['Recall']:.4f}`
                - **F1-Score**: `{train_results['F1-Score']:.4f}`
                """)
            with col2:
                st.subheader("Validation/Test Sequence Parity Metrics")
                st.markdown(f"""
                - **Accuracy**: `{test_results['Accuracy']:.2%}`
                - **Precision**: `{test_results['Precision']:.4f}`
                - **Recall**: `{test_results['Recall']:.4f}`
                - **F1-Score**: `{test_results['F1-Score']:.4f}`
                """)
                
            # Confusion Matrix
            st.subheader("Confusion Matrix (Test Data)")
            preds_lbl = np.argmax(test_preds, axis=1)
            cm, num_c = confusion_matrix(y_test_labels, preds_lbl)
            
            fig_cm, ax_cm = plt.subplots(figsize=(4.5, 3.5))
            fig_cm.patch.set_facecolor('#0E1117')
            ax_cm.set_facecolor('#0E1117')
            
            sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", cbar=False, ax=ax_cm,
                        annot_kws={"size": 12, "weight": "bold"},
                        xticklabels=["Even Parity", "Odd Parity"],
                        yticklabels=["Even Parity", "Odd Parity"])
            
            ax_cm.tick_params(colors='#FAFAFA')
            ax_cm.set_title("Test Confusion Matrix", color='#FAFAFA', pad=10)
            ax_cm.set_xlabel("Predicted Class", color='#FAFAFA')
            ax_cm.set_ylabel("True Class", color='#FAFAFA')
            for spine in ax_cm.spines.values():
                spine.set_color('#31333F')
                
            col_cm1, col_cm2 = st.columns([1, 1])
            with col_cm1:
                st.pyplot(fig_cm)
                plt.close(fig_cm)
            with col_cm2:
                st.write("""
                Parity Check Dynamics:
                * GRU networks learn to toggle their state when seeing a 1 value.
                * The confusion matrix shows whether the recurrent cell reliably counts and maintains the toggled state across the entire sequence.
                """)
    else:
        st.info("Train the model first to view evaluation metrics.")

# ---------------- TAB 4: RECURRENT DYNAMICS ----------------
with tab4:
    st.header("Recurrent Internal State Dynamics")
    
    if st.session_state.is_trained and st.session_state.model is not None:
        model = st.session_state.model
        
        # Locate the GRU layer
        gru_layer = None
        for layer in model.layers:
            if isinstance(layer, GRU):
                gru_layer = layer
                break
                
        col_dyn1, col_dyn2 = st.columns([1, 3])
        
        with col_dyn1:
            st.subheader("Select Sequence")
            test_sample_idx = st.slider("Test Sequence Index", 0, len(X_test) - 1, 0)
            X_sample = X_test[test_sample_idx : test_sample_idx + 1]
            
            st.write("GRU Hidden State Size (H):", hidden_dim)
            if hidden_dim < 2:
                st.warning("Phase space trajectories require a hidden state size (H) >= 2 to plot dimensions h_0 vs h_1.")
            else:
                st.write("This plot shows the 2D trajectory coordinates (h_0, h_1) of the GRU hidden states as they update time step by time step. For harmonic signals, the trajectory orbits a limit cycle in phase space.")
                
        with col_dyn2:
            st.subheader("Hidden State Phase Space Plot")
            fig_trajectory = plot_hidden_trajectory(model, X_sample)
            st.pyplot(fig_trajectory)
            plt.close(fig_trajectory)
            
        st.markdown("---")
        st.subheader("Weight Matrix Heatmaps")
        st.markdown("This heatmap displays the combined weights of the GRU cell gates (Update, Reset, and Candidate gates packed along outputs):")
        
        fig_w, ax_w = plt.subplots(figsize=(6, 4.5))
        fig_w.patch.set_facecolor('#0E1117')
        ax_w.set_facecolor('#0E1117')
        
        sns.heatmap(gru_layer.weights, cmap="coolwarm", center=0.0, ax=ax_w)
        ax_w.tick_params(colors='#FAFAFA')
        ax_w.set_title("Unified Gate Weight Matrix W (Inputs + Hidden to 3*Hidden)", color='#FAFAFA')
        ax_w.set_xlabel("Combined Gate Outputs", color='#FAFAFA')
        ax_w.set_ylabel("Combined Inputs (x_t + h_{t-1})", color='#FAFAFA')
        for spine in ax_w.spines.values():
            spine.set_color('#31333F')
            
        st.pyplot(fig_w)
        plt.close(fig_w)
    else:
        st.info("Train the model to analyze recurrent phase state trajectories and weights heatmaps.")
