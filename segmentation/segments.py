"""Cluster summaries, segment naming and marketing strategy rules."""
import pandas as pd

from .config import LAPSED_RECENCY_DAYS


def summarise_clusters(df: pd.DataFrame, cluster_col="Cluster") -> pd.DataFrame:
    """Per-cluster size, behaviour averages and share of revenue."""
    summary = df.groupby(cluster_col).agg(
        Customer_Count=("CustomerID", "count"),
        Avg_Total_Spend=("Total_Spend", "mean"),
        Median_Total_Spend=("Total_Spend", "median"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Recency=("Recency", "mean"),
        Avg_Order_Value=("Average_Order_Value", "mean"),
        Total_Revenue=("Total_Spend", "sum"),
    )
    summary["Customer_Percentage"] = summary["Customer_Count"] / len(df) * 100
    summary["Revenue_Percentage"] = summary["Total_Revenue"] / summary["Total_Revenue"].sum() * 100
    return summary


def name_segments(df: pd.DataFrame) -> dict:
    """Name the two-cluster solution using only what clustering guarantees.

    Clustering guarantees a difference in value, not in recency, so the
    labels describe value only (e.g. a high-spend customer such as 12346
    can be long inactive and must not be called "Active").
    """
    avg_spend = df.groupby("Cluster")["Total_Spend"].mean()
    high = avg_spend.idxmax()
    return {c: "High-Value Customers" if c == high else "Lower-Value Customers"
            for c in avg_spend.index}


def name_alternative_segments(summary: pd.DataFrame) -> dict:
    """Descriptive names for a multi-cluster solution, from cluster averages."""
    spend_cut = summary["Avg_Total_Spend"].median()
    freq_cut = summary["Avg_Frequency"].median()
    rec_cut = summary["Avg_Recency"].median()
    names = {}
    for cluster, row in summary.iterrows():
        value = "High-Value" if row["Avg_Total_Spend"] > spend_cut else "Lower-Value"
        freq = "Frequent" if row["Avg_Frequency"] > freq_cut else "Infrequent"
        rec = "Recent" if row["Avg_Recency"] <= rec_cut else "Less Recent"
        names[cluster] = f"{value} {freq} {rec}"
    # Guarantee unique names (ties around the medians)
    seen = {}
    for cluster, name in list(names.items()):
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            names[cluster] = f"{name} ({seen[name]})"
    return names


def assign_marketing_strategy(row, spend_threshold, frequency_threshold,
                              lapsed_days=LAPSED_RECENCY_DAYS) -> str:
    """Pick a strategy from spend, frequency, recency and cluster.

    Recency is checked first so lapsed high spenders are never treated as
    active VIPs, and the VIP tier requires membership of the high-value
    cluster so the rule is tied to the clustering.
    """
    high_spend = row["Total_Spend"] > spend_threshold
    high_freq = row["Frequency"] > frequency_threshold
    lapsed = row["Recency"] > lapsed_days
    in_high_cluster = row["Segment_Name"] == "High-Value Customers"

    if lapsed and high_spend:
        return "Reactivation and Personalized Promotions"
    if high_spend and high_freq and in_high_cluster:
        return "VIP Rewards and Exclusive Offers"
    if high_spend:
        return "Upselling and Loyalty Programs"
    if high_freq:
        return "Discount Campaigns and Product Bundles"
    if lapsed:
        return "Reactivation and Personalized Promotions"
    return "Welcome and Second-Purchase Nurture"


def add_marketing_strategy(df: pd.DataFrame):
    """Add a Marketing_Strategy column; return the frame and thresholds used."""
    spend_threshold = df["Total_Spend"].median()
    frequency_threshold = df["Frequency"].median()
    out = df.copy()
    out["Marketing_Strategy"] = out.apply(
        assign_marketing_strategy, axis=1,
        spend_threshold=spend_threshold, frequency_threshold=frequency_threshold,
    )
    return out, spend_threshold, frequency_threshold


def summarise_marketing(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["Segment_Name", "Marketing_Strategy"])
        .agg(Customer_Count=("CustomerID", "count"),
             Avg_Spend=("Total_Spend", "mean"),
             Avg_Frequency=("Frequency", "mean"),
             Avg_Recency=("Recency", "mean"))
        .reset_index()
    )
