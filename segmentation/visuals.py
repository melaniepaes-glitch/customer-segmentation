"""All figures. Every chart is saved to disk and none is shown on screen."""
import matplotlib

matplotlib.use("Agg")  # headless: no plt.show() windows blocking a terminal run
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from .config import FEATURES, VISUALS_DIR  # noqa: E402

sns.set_theme(style="whitegrid")


def _save(fig, name):
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(VISUALS_DIR / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_distributions(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, FEATURES):
        sns.histplot(df[col], bins=25, kde=True, ax=ax)
        ax.set_title(f"Distribution of {col}")
        ax.set_ylabel("Number of Customers")
    fig.tight_layout()
    _save(fig, "feature_distributions.png")


def plot_correlation(df):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df[FEATURES].corr(), annot=True, cmap="coolwarm",
                fmt=".2f", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Customer Purchasing Behavior Correlation")
    _save(fig, "correlation_heatmap.png")


def plot_pairplot(df):
    grid = sns.pairplot(df[FEATURES], diag_kind="hist", corner=True)
    grid.figure.suptitle("Customer Purchasing Behavior", y=1.02)
    grid.savefig(VISUALS_DIR / "pairplot.png", dpi=300)
    plt.close(grid.figure)


def plot_boxplots(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, FEATURES):
        sns.boxplot(y=df[col], ax=ax)
        ax.set_title(f"Outliers in {col}")
    fig.tight_layout()
    _save(fig, "outlier_boxplots.png")


def plot_elbow(results):
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(results["K"], results["Inertia"], marker="o", linewidth=2)
    ax.set(title="Elbow Method for Optimal K", xlabel="Number of Clusters (K)",
           ylabel="Within-Cluster Sum of Squares (Inertia)")
    ax.set_xticks(list(results["K"]))
    _save(fig, "elbow_method.png")


def plot_silhouette(results):
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(results["K"], results["Silhouette_Score"], marker="o", linewidth=2)
    ax.set(title="Silhouette Score by Number of Clusters",
           xlabel="Number of Clusters (K)", ylabel="Average Silhouette Score")
    ax.set_xticks(list(results["K"]))
    _save(fig, "silhouette_scores.png")


def plot_clusters_2d(df, hue="Segment_Name", filename="customer_clusters_2d.png",
                     title="Customer Segments: Spending vs Purchase Frequency"):
    """Spend vs frequency on log-log axes so the large majority of customers
    near the origin remain visible alongside the very large accounts."""
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.scatterplot(data=df, x="Total_Spend", y="Frequency", hue=hue,
                    palette="viridis", s=45, alpha=0.6, ax=ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(title=title + " (log scales)",
           xlabel="Total Customer Spend (£, log scale)",
           ylabel="Purchase Frequency (invoices, log scale)")
    ax.legend(title="Segment")
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, filename)


def plot_clusters_3d(df):
    """Interactive 3D view on log axes. plotly.js is loaded from a CDN so the
    HTML file is a few hundred KB instead of ~5 MB."""
    try:
        import plotly.express as px
    except ImportError:
        print("plotly not installed: skipping interactive 3D chart.")
        return
    plot_df = df.assign(Total_Spend=df["Total_Spend"].round(2))
    fig = px.scatter_3d(
        plot_df, x="Total_Spend", y="Frequency", z="Recency",
        color="Segment_Name", hover_data=["CustomerID"],
        title="3D Customer Segmentation Using K-Means (log axes)",
        labels={"Total_Spend": "Total Spend (£)", "Frequency": "Purchase Frequency",
                "Recency": "Recency (days)", "Segment_Name": "Segment"},
        opacity=0.7,
    )
    fig.update_traces(marker_size=3)
    fig.update_layout(scene={"xaxis": {"type": "log"}, "yaxis": {"type": "log"},
                             "zaxis": {"type": "log"}})
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(VISUALS_DIR / "customer_clusters_3d.html", include_plotlyjs="cdn")


def plot_segment_distribution(df, order):
    counts = df["Segment_Name"].value_counts().reindex(order)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index,
                palette="Set2", legend=False, ax=ax)
    for i, count in enumerate(counts.values):
        ax.text(i, count + counts.max() * 0.01, str(count), ha="center")
    ax.set(title="Customer Distribution Across Segments",
           xlabel="Customer Segment", ylabel="Number of Customers",
           ylim=(0, counts.max() * 1.15))
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _save(fig, "customer_segment_distribution.png")


def plot_segment_profiles(df, order, filename="customer_segment_profiles.png"):
    profile = df.groupby("Segment_Name")[FEATURES].mean().reindex(order)
    normalised = (profile - df[FEATURES].mean()) / df[FEATURES].std()
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(normalised, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set(title="Customer Segment Behavioral Profiles",
           xlabel="Customer Behavior Features", ylabel="Customer Segment")
    _save(fig, filename)
    return profile
