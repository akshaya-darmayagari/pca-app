import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="PCA Dimensionality Reduction Suite",
    page_icon="🧬",
    layout="wide"
)

# Warm Sand & Terracotta Minimalist Theme CSS
st.markdown("""
<style>
/* App Main Container - Warm Sand Background */
[data-testid="stAppViewContainer"] {
    background-color: #fbf9f4;
}

/* Sidebar background styling - Muted Linen Grey */
[data-testid="stSidebar"] {
    background-color: #f3efe6;
    border-right: 1px solid #e7dfd1;
}

/* Base Headings and Text Color Configuration (Dark Charcoal Slate) */
h1, h2, h3, h4, h5, h6, .stMarkdown p, label, .stMetricValue, [data-testid="stHeader"] {
    color: #1e293b !important;
    font-family: 'Segoe UI', system-ui, sans-serif;
}

/* Header container with clean Editorial styling */
.hero-banner {
    background-color: #ffffff;
    padding: 35px;
    border-radius: 16px;
    border: 1px solid #e7dfd1;
    border-bottom: 4px solid #c2410c;
    box-shadow: 0px 10px 30px rgba(194, 65, 12, 0.03);
    margin-bottom: 30px;
    text-align: center;
}

.hero-banner h1 {
    color: #7c2d12 !important;
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 38px;
    font-weight: 700;
    margin-bottom: 5px;
}

.hero-banner p {
    color: #c2410c !important;
    font-size: 16px;
    font-weight: 500;
}

/* Styled metric card panels - Clean Linen Slabs with warm terracotta borders */
div[data-testid="metric-container"] {
    background-color: #ffffff;
    border: 1px solid #e7dfd1;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 4px 20px rgba(194, 65, 12, 0.02);
}

/* Card panels for organizing inputs and statistics */
.input-card {
    background-color: #ffffff;
    border: 1px solid #e7dfd1;
    border-radius: 12px;
    padding: 25px;
    margin-bottom: 20px;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.02);
}

/* DataFrame styling */
.stDataFrame {
    background-color: white !important;
    border-radius: 8px;
}

/* Main action buttons styled in Terracotta gradient */
.stButton > button {
    background: linear-gradient(135deg, #c2410c, #9a3412);
    color: white !important;
    font-weight: 700;
    border-radius: 8px;
    padding: 12px 30px;
    border: none;
    cursor: pointer;
    box-shadow: 0px 4px 15px rgba(194, 65, 12, 0.2);
    transition: all 0.2s ease;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #9a3412, #7c2d12);
    box-shadow: 0px 6px 20px rgba(194, 65, 12, 0.3);
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)

# Hero Banner
st.markdown("""
<div class="hero-banner">
    <h1>PRINCIPAL COMPONENT ANALYSIS (PCA)</h1>
    <p>High-Dimensional Feature Compression Suite • Information-Preserving Linear Projections</p>
</div>
""", unsafe_allow_html=True)

# Load Model & Scaler safely
DIR_PATH = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(DIR_PATH, "models", "pca_model.pkl")
scaler_path = os.path.join(DIR_PATH, "models", "scaler.pkl")
file_path = os.path.join(DIR_PATH, "data", "diabetes_pca.csv")

try:
    pca = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    df = pd.read_csv(file_path)
except FileNotFoundError:
    st.error("Model artifacts not found. Please run model_training.py first.")
    st.stop()

X = df.drop("Progression", axis=1)
y = df["Progression"]

# Persistent configuration sidebar
with st.sidebar:
    st.markdown("### Compression Parameters")
    st.info(f"**Original Dimensions:** {X.shape[1]}")
    st.info(f"**Retained Components:** {pca.n_components_}")
    st.info(f"**Explained Variance:** {sum(pca.explained_variance_ratio_) * 100:.2f}%")
    st.write("Configured to automatically explain at least 90% of the total feature space variance.")

# Top horizontal navigation tabs
tab_dashboard, tab_scree, tab_projection, tab_calculator = st.tabs([
    "📊 Dimensionality Summary", 
    "📈 Scree & Variance Curves", 
    "🔎 2D Coordinate Projection", 
    "🔮 Coordinate Compressor"
])

# ========================================
# TAB 1: DIMENSIONALITY SUMMARY
# ========================================
with tab_dashboard:
    st.subheader("Structure Statistics")

    col1, col2, col3 = st.columns(3)
    col1.metric("Original Feature Dimensions", X.shape[1])
    col2.metric("Compressed Dimensions (PC Space)", pca.n_components_)
    col3.metric("Preserved Information Variance", f"{sum(pca.explained_variance_ratio_) * 100:.2f}%")

    st.markdown("---")
    
    st.subheader("Data Matrix Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Statistical Variance Summary")
    st.dataframe(df.describe(), use_container_width=True)

# ========================================
# TAB 2: SCREE & VARIANCE CURVES
# ========================================
with tab_scree:
    st.subheader("Information Extraction Curves")
    
    col_explanation, col_charts = st.columns([1, 2])
    
    with col_explanation:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("### ℹ️ Explaining PCA Variance")
        st.write("""
        * **Scree Plot:** Displays the individual percentage of the dataset's variance captured by each generated Principal Component.
        * **Cumulative Curve:** Shows how the captured variance accumulates. The horizontal dashed line marks the configured **90% information threshold**, illustrating why the algorithm chose this specific number of components.
        """)
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col_charts:
        # Variance stats
        explained_variance = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)

        # Plotly Scree Plot
        fig_scree = go.Figure()
        fig_scree.add_trace(go.Bar(
            x=[f"PC {i+1}" for i in range(len(explained_variance))],
            y=explained_variance * 100,
            name="Individual Variance (%)",
            marker_color="#c2410c"
        ))
        fig_scree.add_trace(go.Scatter(
            x=[f"PC {i+1}" for i in range(len(explained_variance))],
            y=cumulative_variance * 100,
            name="Cumulative Variance (%)",
            line=dict(color="#1e293b", width=3)
        ))
        
        fig_scree.update_layout(
            title="Scree & Cumulative Variance Plot",
            xaxis_title="Principal Components",
            yaxis_title="Explained Variance (%)",
            paper_bgcolor="#fbf9f4",
            plot_bgcolor="#ffffff",
            font_color="#1e293b",
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )
        st.plotly_chart(fig_scree, use_container_width=True)

# ========================================
# TAB 3: 2D COORDINATE PROJECTION
# ========================================
with tab_projection:
    st.subheader("2D Projection Space (PC1 vs PC2)")
    
    col_proj_desc, col_proj_plot = st.columns([1, 2])
    
    with col_proj_desc:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("### 🔎 Projecting 10 Dimensions to 2")
        st.write("""
        By projecting the 10-dimensional diabetes dataset onto its first two Principal Components (PC1 and PC2), we can visually examine the distribution space.
        
        The continuous color scale represents the true **Disease Progression Index** values. Notice how the linear projection naturally aligns the gradient intensity across the component plane.
        """)
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col_proj_plot:
        X_scaled = scaler.transform(X)
        X_projected = pca.transform(X_scaled)
        
        proj_df = pd.DataFrame(X_projected[:, :2], columns=["PC 1", "PC 2"])
        proj_df["Disease Progression"] = y
        
        # Build interactive Plotly Scatter with continuous scale
        fig_proj = px.scatter(
            proj_df, 
            x="PC 1", 
            y="PC 2", 
            color="Disease Progression",
            title="2D Principal Component Space Projection Map",
            color_continuous_scale="viridis",
            template="plotly_white"
        )
        
        fig_proj.update_layout(
            paper_bgcolor="#fbf9f4",
            plot_bgcolor="#ffffff",
            font_color="#1e293b",
            margin=dict(l=20, r=20, t=40, b=20)
        )
        
        st.plotly_chart(fig_proj, use_container_width=True)

# ========================================
# TAB 4: COORDINATE COMPRESSOR
# ========================================
with tab_calculator:
    st.subheader("Real-Time Dimensionality Compressor")
    st.write("Enter patient metrics below. PCA will scale and compress these 10 features into your lower-dimensional coordinate space.")
    st.markdown("<br>", unsafe_allow_html=True)

    # Pre-populate inputs with feature means to maximize usability (UX Upgrade)
    means = X.mean().to_dict()
    
    col_grp1, col_grp2, col_grp3 = st.columns(3)

    with col_grp1:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='color: #1e293b !important;'>👤 Demographics & Vitals</h3>", unsafe_allow_html=True)
        age = st.number_input("Age (Scaled)", value=means["age"])
        sex = st.number_input("Sex (Scaled)", value=means["sex"])
        bmi = st.number_input("BMI (Scaled)", value=means["bmi"])
        bp = st.number_input("Blood Pressure (Scaled)", value=means["bp"])
        st.markdown('</div>', unsafe_allow_html=True)

    with col_grp2:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='color: #1e293b !important;'>🩸 Serum Metrics I</h3>", unsafe_allow_html=True)
        s1 = st.number_input("T-Cells (s1)", value=means["s1"])
        s2 = st.number_input("Low-Density Lipoproteins (s2)", value=means["s2"])
        s3 = st.number_input("High-Density Lipoproteins (s3)", value=means["s3"])
        st.markdown('</div>', unsafe_allow_html=True)

    with col_grp3:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='color: #1e293b !important;'>🩸 Serum Metrics II</h3>", unsafe_allow_html=True)
        s4 = st.number_input("Thyroid Stimulating Hormone (s4)", value=means["s4"])
        s5 = st.number_input("Lamotrigine (s5)", value=means["s5"])
        s6 = st.number_input("Blood Sugar (s6)", value=means["s6"])
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Process inputs on click
    if st.button("COMPRESS CODES (PROJECT TO PC SPACE)", use_container_width=True):
        # Package row into structured array aligning with original 10 features
        raw_row = np.array([[age, sex, bmi, bp, s1, s2, s3, s4, s5, s6]])
        
        scaled_row = scaler.transform(raw_row)
        projected_row = pca.transform(scaled_row)[0]

        # Display output coordinates
        st.subheader("Dimensional Projection Output Coordinates")
        
        col_res1, col_res2 = st.columns(2)
        
        col_res1.metric("Principal Component 1 (PC1) Coordinate", f"{projected_row[0]:.4f}")
        col_res2.metric("Principal Component 2 (PC2) Coordinate", f"{projected_row[1]:.4f}")
        
        # Display full multi-dimensional vector in a clean structured table
        st.markdown("<br>", unsafe_allow_html=True)
        st.write("Full Projected Component Vector Array:")
        vector_df = pd.DataFrame([projected_row], columns=[f"PC {i+1}" for i in range(pca.n_components_)])
        st.dataframe(vector_df, use_container_width=True)
