import streamlit as st
import pandas as pd
import numpy as np

from utils.visualization import plot_univariate, plot_bivariate
from utils.ai_summary import get_feature_summary, get_relationship_summary
from utils.prediction import train_model, predict_value

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Dashboard",
    page_icon="🤖",
    layout="wide",
)

# ─── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("🤖 AI Dashboard")
st.sidebar.markdown("---")

api_key = st.sidebar.text_input("🔑 Gemini API Key", type="password",
                                 help="Enter your Google Gemini API key for AI-powered summaries")

st.sidebar.markdown("---")
uploaded_file = st.sidebar.file_uploader("📁 Upload Dataset (CSV)", type=["csv"])

# ─── Load Data ──────────────────────────────────────────────────────────────────
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success(f"✅ Loaded {df.shape[0]} rows × {df.shape[1]} columns")

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    all_cols = df.columns.tolist()

    # ─── Main Tabs ──────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📊 Feature Analysis",
        "🔮 Predict",
        "🔗 Relationship Generator",
    ])

    # ════════════════════════════════════════════════════════════════════════════
    #  TAB 1 — Feature Analysis + AI Summary
    # ════════════════════════════════════════════════════════════════════════════
    with tab1:
        st.header("📊 Feature Analysis")
        st.markdown("Select a feature and graph type to visualize its distribution. "
                     "An AI-powered summary will be generated automatically.")

        col1, col2 = st.columns(2)
        with col1:
            selected_feature = st.selectbox("Select Feature", all_cols, key="feat_analysis")
        with col2:
            graph_type = st.selectbox("Select Graph Type",
                                      ["Histogram", "Box Plot", "KDE Plot", "Bar Chart"],
                                      key="graph_type")

        if st.button("🚀 Generate Analysis", key="btn_analysis"):
            # Plot
            fig = plot_univariate(df, selected_feature, graph_type)
            st.pyplot(fig)

            # Stats
            st.subheader("📈 Statistics")
            if selected_feature in numeric_cols:
                stats = df[selected_feature].describe().to_dict()
                stats_df = pd.DataFrame(stats.items(), columns=["Metric", "Value"])
                st.dataframe(stats_df, use_container_width=True, hide_index=True)
            else:
                stats = {
                    "count": df[selected_feature].count(),
                    "unique": df[selected_feature].nunique(),
                    "top": df[selected_feature].mode()[0] if not df[selected_feature].mode().empty else "N/A",
                    "freq": df[selected_feature].value_counts().iloc[0] if not df[selected_feature].value_counts().empty else 0,
                }
                stats_df = pd.DataFrame(stats.items(), columns=["Metric", "Value"])
                st.dataframe(stats_df, use_container_width=True, hide_index=True)

            # AI Summary
            st.subheader("🤖 AI Summary")
            with st.spinner("Generating AI summary..."):
                summary = get_feature_summary(api_key, selected_feature, stats)
            st.markdown(summary)

    # ════════════════════════════════════════════════════════════════════════════
    #  TAB 2 — ML Prediction
    # ════════════════════════════════════════════════════════════════════════════
    with tab2:
        st.header("🔮 Predict New Values")
        st.markdown("Select a target variable and features to train a model, "
                     "then input new values to get predictions.")

        col1, col2 = st.columns(2)
        with col1:
            target_col = st.selectbox("🎯 Target Variable", all_cols, key="target_col")
        with col2:
            model_type = st.selectbox("🧠 Model Type",
                                      ["Linear Regression", "Random Forest"],
                                      key="model_type")

        available_features = [c for c in all_cols if c != target_col]
        feature_cols = st.multiselect("📋 Select Feature Columns", available_features,
                                      default=available_features[:3] if len(available_features) >= 3 else available_features,
                                      key="feature_cols")

        if st.button("⚡ Train Model", key="btn_train"):
            if len(feature_cols) < 1:
                st.error("Please select at least one feature column.")
            else:
                with st.spinner("Training model..."):
                    try:
                        model, metrics, label_encoders, feat_cols = train_model(
                            df.dropna(subset=[target_col] + feature_cols),
                            target_col, feature_cols, model_type
                        )
                        st.session_state["model"] = model
                        st.session_state["label_encoders"] = label_encoders
                        st.session_state["feat_cols"] = feat_cols
                        st.session_state["model_trained"] = True

                        st.success("✅ Model trained successfully!")
                        st.subheader("📊 Model Metrics")
                        metrics_df = pd.DataFrame(metrics.items(), columns=["Metric", "Value"])
                        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
                    except Exception as e:
                        st.error(f"❌ Error training model: {str(e)}")

        # Prediction input form
        if st.session_state.get("model_trained", False):
            st.markdown("---")
            st.subheader("🔮 Enter New Values for Prediction")

            feat_cols = st.session_state["feat_cols"]
            input_values = {}

            cols = st.columns(min(len(feat_cols), 3))
            for i, col_name in enumerate(feat_cols):
                with cols[i % 3]:
                    if df[col_name].dtype == "object":
                        unique_vals = df[col_name].dropna().unique().tolist()
                        input_values[col_name] = st.selectbox(
                            f"{col_name}", unique_vals, key=f"pred_{col_name}"
                        )
                    else:
                        input_values[col_name] = st.number_input(
                            f"{col_name}",
                            value=float(df[col_name].mean()),
                            key=f"pred_{col_name}"
                        )

            if st.button("🎯 Predict", key="btn_predict"):
                try:
                    prediction = predict_value(
                        st.session_state["model"],
                        input_values,
                        st.session_state["label_encoders"],
                        feat_cols
                    )
                    st.success(f"### 🎯 Predicted Value: **{prediction:.4f}**")
                except Exception as e:
                    st.error(f"❌ Prediction error: {str(e)}")

    # ════════════════════════════════════════════════════════════════════════════
    #  TAB 3 — Auto Relationship Generator
    # ════════════════════════════════════════════════════════════════════════════
    with tab3:
        st.header("🔗 Auto Relationship Generator")
        st.markdown("Select two features to discover their relationship. "
                     "The system will visualize the connection and provide an AI explanation.")

        if len(numeric_cols) < 2:
            st.warning("⚠️ Need at least 2 numeric columns for relationship analysis.")
        else:
            col1, col2 = st.columns(2)
            with col1:
                feat_a = st.selectbox("Feature A", numeric_cols, index=0, key="rel_feat_a")
            with col2:
                feat_b = st.selectbox("Feature B", numeric_cols,
                                      index=min(1, len(numeric_cols) - 1), key="rel_feat_b")

            graph_type_rel = st.selectbox("Graph Type",
                                          ["Scatter Plot", "Correlation Heatmap", "Line Plot"],
                                          key="rel_graph_type")

            if st.button("🔍 Analyze Relationship", key="btn_relationship"):
                if feat_a == feat_b:
                    st.warning("⚠️ Please select two different features.")
                else:
                    # Plot
                    fig = plot_bivariate(df, feat_a, feat_b, graph_type_rel)
                    st.pyplot(fig)

                    # Correlation
                    correlation = df[[feat_a, feat_b]].corr().iloc[0, 1]

                    st.subheader("📊 Correlation Analysis")
                    corr_col1, corr_col2, corr_col3 = st.columns(3)
                    with corr_col1:
                        st.metric("Pearson Correlation", f"{correlation:.4f}")
                    with corr_col2:
                        strength = "Strong" if abs(correlation) > 0.7 else "Moderate" if abs(correlation) > 0.4 else "Weak"
                        st.metric("Strength", strength)
                    with corr_col3:
                        direction = "Positive" if correlation > 0 else "Negative"
                        st.metric("Direction", direction)

                    # AI Summary
                    st.subheader("🤖 AI Relationship Summary")
                    stats_text = (
                        f"{feat_a}: mean={df[feat_a].mean():.2f}, std={df[feat_a].std():.2f}\n"
                        f"{feat_b}: mean={df[feat_b].mean():.2f}, std={df[feat_b].std():.2f}"
                    )
                    with st.spinner("Generating AI summary..."):
                        summary = get_relationship_summary(api_key, feat_a, feat_b, correlation, stats_text)
                    st.markdown(summary)

else:
    # ─── Landing Page ───────────────────────────────────────────────────────────
    st.title("🤖 AI Dashboard")
    st.markdown("### Welcome to the AI-Powered Data Dashboard!")
    st.markdown(
        """
        Upload a CSV dataset using the sidebar to get started. This dashboard provides:

        - **📊 Feature Analysis** — Visualize any feature with AI-powered summaries
        - **🔮 Predict** — Train ML models and predict new values
        - **🔗 Relationship Generator** — Discover relationships between features with AI explanations

        ---
        **Getting Started:**
        1. Upload a CSV file using the sidebar
        2. (Optional) Enter your Gemini API key for AI-powered insights
        3. Explore the three tabs above!
        """
    )
