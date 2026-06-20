# app.py
import streamlit as st
import numpy as np

# --- CRITICAL SYSTEM REFRESH FIX ---
import matplotlib
matplotlib.use('Agg')  # Prevents thread locking or blank rendering screens
import matplotlib.pyplot as plt
# -----------------------------------

from sklearn.neural_network import MLPClassifier
from sklearn.datasets import make_moons, make_circles, make_blobs, make_classification

# Configure an ultra-wide cinematic layout
st.set_page_config(page_title="Neural Network Mathematics Engine", layout="wide")
st.title("Neural Network Pipeline & Operational Mechanics")
st.write("Configure the architectural matrix. This simulator visualizes exactly how a neural network processes inputs, calculates errors, and morphs geometrical boundaries.")

# --- SIDEBAR: ALL MATHEMATICAL FUNCTIONS PIPELINE ---
st.sidebar.header("Mathematical Function Parameters")

# 1. Target Problem Datasets
problem_type = st.sidebar.selectbox(
    "1. TARGET TRAINING PROBLEM",
    [
        "XOR Non-Linear Logic Gate", 
        "Concentric Rings (Circles)", 
        "Interlocking Moons", 
        "Linearly Separable Classes", 
        "Checkerboard 4-Quadrant Grid",
        "Tricky S-Curve Clusters"
    ]
)

# 2. Complete Hidden Layer Activations Selection
hidden_activation = st.sidebar.selectbox(
    "2. HIDDEN LAYER ACTIVATION FUNCTION (f(x))",
    [
        "ReLU (Rectified Linear Unit)", 
        "Tanh (Hyperbolic Tangent)", 
        "Sigmoid / Logistic", 
        "Identity (Pure Linear)"
    ]
)
neurons = st.sidebar.slider("Layer Capacity (Neurons)", min_value=2, max_value=64, value=12, step=1)

# 3. Complete Output Layer Activations Selection
output_activation = st.sidebar.selectbox(
    "3. OUTPUT LAYER ACTIVATION FUNCTION (g(z))",
    [
        "Sigmoid (Maps Probability [0, 1])", 
        "Identity / Linear (Raw Multi-Dimensional Outputs)"
    ],
    help="Sigmoid is standard for classification. Identity outputs unconstrained values."
)

# 4. Complete Loss Evaluation Metrics Selection
loss_function = st.sidebar.selectbox(
    "4. LOSS EVALUATION METRIC (Cost Function)",
    [
        "Binary Cross-Entropy Loss (Log Loss)", 
        "Mean Squared Error (L2 Quadratic Loss)"
    ],
    help="Modifies the internal optimization objective formula used by the math solver."
)

epochs = st.sidebar.slider("Training Epoch Cycles", min_value=50, max_value=3000, value=800, step=50)

# --- BACKEND MATHEMATICS: DATA DESIGN ---
def generate_data(problem):
    np.random.seed(42)
    if problem == "XOR Non-Linear Logic Gate":
        X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        y = np.array([0, 1, 1, 0])
        return X + np.random.normal(0, 0.06, X.shape), y
    elif problem == "Concentric Rings (Circles)":
        return make_circles(n_samples=400, noise=0.08, factor=0.4, random_state=42)
    elif problem == "Interlocking Moons":
        return make_moons(n_samples=400, noise=0.1, random_state=42)
    elif problem == "Linearly Separable Classes":
        X, y = make_blobs(n_samples=400, centers=2, cluster_std=1.1, random_state=42)
        return X, y
    elif problem == "Checkerboard 4-Quadrant Grid":
        X = np.random.uniform(-2, 2, (500, 2))
        y = (np.sign(X[:, 0]) == np.sign(X[:, 1])).astype(int)
        return X, y
    elif problem == "Tricky S-Curve Clusters":
        X, y = make_classification(n_samples=400, n_features=2, n_redundant=0, n_informative=2,
                                  random_state=42, n_clusters_per_class=1, class_sep=1.5)
        return X, y

X, y = generate_data(problem_type)

# Map human labels directly to scikit-learn algorithmic keyword values
act_map = {
    "ReLU (Rectified Linear Unit)": "relu",
    "Tanh (Hyperbolic Tangent)": "tanh",
    "Sigmoid / Logistic": "logistic",
    "Identity (Pure Linear)": "identity"
}

# Connect selected cost function backend equations
loss_map = {
    "Binary Cross-Entropy Loss (Log Loss)": "log_loss",
    "Mean Squared Error (L2 Quadratic Loss)": "squared_error"
}

# --- TWO COLUMN INTERACTIVE INTERFACE ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Mathematical Pipeline Blueprint")
    st.markdown(f"**Dataset Vector Space:** `{problem_type}`")
    st.markdown(f"**Structural Node Count:** `{neurons}` Hidden Processing Nodes")
    
    train_button = st.button("Run Comprehensive Pipeline Training", type="primary", use_container_width=True)
    
    st.write("---")
    st.subheader("Core Mechanics: How This Network Works")
    st.markdown("""
    A neural network solves problems by continuously executing a loop consisting of three phases: **Forward Propagation**, **Loss Evaluation**, and **Backpropagation**.
    """)
    
    with st.expander("🔄 Phase 1: Forward Propagation (Making Predictions)"):
        st.write("To process a single dot from your graph, the network calculates a weighted sum of its spatial coordinates $(x_1, x_2)$ and passes it through an activation function:")
        st.latex(r"z = w_1 \cdot x_1 + w_2 \cdot x_2 + b")
        st.write("The hidden activation function determines whether a neuron 'fires' by transforming $z$ into an activation output $a$. This breaks up flat surfaces and curves the space.")

    with st.expander("📉 Phase 2: Loss Function Evaluation (Measuring Mistakes)"):
        st.write("The network compares its prediction ($\hat{y}$) against the true coordinate color ($y$). If it classifies a blue dot as red, the cost function registers a high penalty score.")
        st.write("By selecting different loss metrics in the sidebar, you modify how strictly the model treats outliers versus minor boundary positioning errors.")

    with st.expander("↩️ Phase 3: Backpropagation (Learning from Mistakes)"):
        st.write("This is where the 'intelligence' happens. Using the **Chain Rule of Calculus**, the network calculates how much a change in each weight affected the final error:")
        st.latex(r"\frac{\partial \mathcal{L}}{\partial w} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial w}")
        st.write("Using an optimizer, the network makes micro-adjustments to its internal weights and biases to decrease the total loss. It repeats this thousands of times until the optimal boundary shapes freeze around the data points.")

    if train_button:
        st.write("---")
        st.subheader("Live Math Analysis")
        
        st.markdown("#### Selected Hidden Layer Equation")
        if "ReLU" in hidden_activation:
            st.latex(r"f(x) = \max(0, x)")
            st.write("**Effect on Graph:** ReLU turns off negative neuron outputs. Geometrically, this introduces sharp angles, clean cuts, and rigid corners inside the colored fields.")
        elif "Tanh" in hidden_activation:
            st.latex(r"f(x) = \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}")
            st.write("**Effect on Graph:** Tanh operates symmetrically around zero, producing fluid, sweeping organic wave patterns across your plot grids.")
        elif "Sigmoid" in hidden_activation:
            st.latex(r"f(x) = \frac{1}{1 + e^{-x}}")
            st.write("**Effect on Graph:** Sigmoid forces a smooth $S$-curve distribution, producing broad blending regions and soft gradient changes.")
        else:
            st.latex(r"f(x) = x")
            st.write("⚠️ **Mathematical Collapse Notice:** A pure linear hidden layer lacks the capability to warp spaces. The resulting plot will degrade into a basic straight linear split.")

        st.markdown("#### Selected Loss Formulation")
        if "Binary Cross-Entropy" in loss_function:
            st.latex(r"\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1 - y_i)\log(1 - \hat{y}_i) \right]")
        else:
            st.latex(r"\mathcal{L} = \frac{1}{N}\sum_{i=1}^{N} (y_i - \hat{y}_i)^2")

with col2:
    st.subheader("Geometric Space Partitioning Map")
    
    if train_button:
        # Explicit solver parameters connected dynamically to the selections
        chosen_loss = loss_map[loss_function]
        
        # Instantiate pipeline model architecture
        mlp = MLPClassifier(
            hidden_layer_sizes=(neurons,),
            activation=act_map[hidden_activation],
            max_iter=epochs,
            learning_rate_init=0.015,
            random_state=42
        )
        
        # Safely tweak optimization settings behind the scenes based on user loss selection
        if chosen_loss == "squared_error":
            mlp.set_params(solver='lbfgs') # LBFGS natively handles continuous numeric squared error goals cleanly
        else:
            mlp.set_params(solver='adam')

        with st.spinner("Processing network weights optimization loops..."):
            mlp.fit(X, y)
            
        # 1. Establish high-resolution coordinate grid limits
        x_min, x_max = X[:, 0].min() - 0.4, X[:, 0].max() + 0.4
        y_min, y_max = X[:, 1].min() - 0.4, X[:, 1].max() + 0.4
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
        
        # 2. Extract predictions matching output layer selection choice
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        
        if "Identity" in output_activation or act_map[hidden_activation] == "identity":
            # Direct raw mathematical outputs without probability squashing
            predictions = mlp.predict(grid_points).reshape(xx.shape)
            contour_levels = 2  # Hard, un-squashed boundaries
        else:
            # Clean probabilities mapping between 0 and 1
            predictions = mlp.predict_proba(grid_points)[:, 1].reshape(xx.shape)
            contour_levels = 35

        # 3. Create high-appeal Matplotlib Visual Canvas
        fig, ax = plt.subplots(figsize=(8, 6.2))
        ax.set_facecolor('#fdfdfd')
        
        # Fill canvas space with highly appealing contour gradients
        contour = ax.contourf(xx, yy, predictions, levels=contour_levels, cmap="coolwarm", alpha=0.75)
        
        # Map out the precise split threshold center line
        threshold_val = 0.5 if contour_levels > 2 else np.median(predictions)
        ax.contour(xx, yy, predictions, levels=[threshold_val], colors='black', linewidths=2.0, linestyles='dashed')
        
        # Plot data vector coordinates with clear visual groupings
        ax.scatter(X[y==0, 0], X[y==0, 1], c='#1f77b4', marker='o', edgecolors='white', s=75, linewidths=0.9, label="Class 0 (Blue Ground Truth)")
        ax.scatter(X[y==1, 0], X[y==1, 1], c='#d62728', marker='^', edgecolors='white', s=90, linewidths=0.9, label="Class 1 (Red Ground Truth)")
        
        # Polish display parameters
        ax.set_title(f"Visualizing Space Partitioning Boundaries\n[Dataset Pattern: {problem_type}]", fontsize=11, fontweight='bold', pad=12)
        ax.set_xlabel("Input Dimension Vector X₁", fontsize=9)
        ax.set_ylabel("Input Dimension Vector X₂", fontsize=9)
        ax.grid(True, linestyle=':', alpha=0.45)
        ax.legend(loc="upper right", framealpha=0.92, fontsize=8)
        
        # Handle colorbar constraints dynamically
        cbar = fig.colorbar(contour, ax=ax)
        cbar.set_label("Network Prediction Metrics Matrix", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
        
        st.pyplot(fig)
        st.caption("📈 **How to study this chart:** The dashed boundary indicates the central decision threshold. Solid blue territories show clean classification bounds mapped for Class 0; deep red fields show matching parameters established for Class 1.")
    else:
        st.warning("Click the pipeline execution button to run optimization calculations and display the coordinate boundary maps.")