import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st


def plot_univariate(df, feature, graph_type):
    """Generate a univariate plot for the selected feature."""
    fig, ax = plt.subplots(figsize=(10, 5))

    if graph_type == "Histogram":
        sns.histplot(df[feature], kde=True, ax=ax, color="#4A90D9", edgecolor="white")
        ax.set_title(f"Histogram of {feature}", fontsize=14, fontweight="bold")

    elif graph_type == "Box Plot":
        sns.boxplot(x=df[feature], ax=ax, color="#4A90D9")
        ax.set_title(f"Box Plot of {feature}", fontsize=14, fontweight="bold")

    elif graph_type == "KDE Plot":
        sns.kdeplot(df[feature], fill=True, ax=ax, color="#4A90D9")
        ax.set_title(f"KDE Plot of {feature}", fontsize=14, fontweight="bold")

    elif graph_type == "Bar Chart":
        value_counts = df[feature].value_counts().head(20)
        sns.barplot(x=value_counts.index, y=value_counts.values, ax=ax, color="#4A90D9")
        ax.set_title(f"Bar Chart of {feature}", fontsize=14, fontweight="bold")
        plt.xticks(rotation=45, ha="right")

    ax.set_xlabel(feature, fontsize=12)
    ax.set_ylabel("Count / Value", fontsize=12)
    plt.tight_layout()
    return fig


def plot_bivariate(df, feature_a, feature_b, graph_type):
    """Generate a bivariate plot for the selected features."""
    fig, ax = plt.subplots(figsize=(10, 5))

    if graph_type == "Scatter Plot":
        sns.scatterplot(x=df[feature_a], y=df[feature_b], ax=ax, color="#4A90D9", alpha=0.6)
        ax.set_title(f"{feature_a} vs {feature_b}", fontsize=14, fontweight="bold")

    elif graph_type == "Correlation Heatmap":
        corr_data = df[[feature_a, feature_b]].corr()
        sns.heatmap(corr_data, annot=True, cmap="coolwarm", ax=ax, fmt=".3f",
                    linewidths=1, square=True, cbar_kws={"shrink": 0.8})
        ax.set_title(f"Correlation: {feature_a} & {feature_b}", fontsize=14, fontweight="bold")

    elif graph_type == "Line Plot":
        ax.plot(df[feature_a].values, label=feature_a, color="#4A90D9")
        ax.plot(df[feature_b].values, label=feature_b, color="#E74C3C")
        ax.set_title(f"Line Plot: {feature_a} & {feature_b}", fontsize=14, fontweight="bold")
        ax.legend()

    ax.set_xlabel(feature_a, fontsize=12)
    ax.set_ylabel(feature_b, fontsize=12)
    plt.tight_layout()
    return fig
