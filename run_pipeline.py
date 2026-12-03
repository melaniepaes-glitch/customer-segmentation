"""Run the full customer segmentation pipeline.

    python run_pipeline.py            # uses data/raw/data.csv
"""
import argparse
from pathlib import Path

from segmentation import data, modeling, segments, visuals
from segmentation.config import (ALTERNATIVE_K, FEATURES, PROCESSED_DIR,
                                 RAW_DATA_PATH, REPORTS_DIR, VISUALS_DIR)


def main(raw_path=RAW_DATA_PATH):
    for folder in (PROCESSED_DIR, REPORTS_DIR, VISUALS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    # 1. Load, clean, build customer-level RFM table
    raw = data.load_raw(raw_path)
    print(f"Raw invoice lines: {len(raw):,}")
    transactions = data.clean_transactions(raw)
    rfm = data.build_rfm(transactions)
    print(f"Customers: {len(rfm):,}")

    # 2. EDA (outliers are reported, then retained on purpose; see modeling.py)
    outliers = modeling.outlier_summary(rfm)
    outliers.to_csv(REPORTS_DIR / "outlier_summary.csv", index=False)
    print(outliers.round(2).to_string(index=False))
    visuals.plot_distributions(rfm)
    visuals.plot_correlation(rfm)
    visuals.plot_pairplot(rfm)
    visuals.plot_boxplots(rfm)

    # 3. Choose K (elbow + silhouette)
    scaled = modeling.scale_features(rfm)
    results = modeling.evaluate_k(scaled)
    results.to_csv(REPORTS_DIR / "cluster_evaluation.csv", index=False)
    visuals.plot_elbow(results)
    visuals.plot_silhouette(results)
    best_k = int(results.loc[results["Silhouette_Score"].idxmax(), "K"])
    print(f"Best K by silhouette: {best_k}")

    # 4. Final model + segment naming
    df = rfm.copy()
    df["Cluster"], final_score = modeling.fit_clusters(scaled, best_k)
    print(f"Final silhouette: {final_score:.4f}")
    cluster_summary = segments.summarise_clusters(df)
    cluster_summary.to_csv(REPORTS_DIR / "cluster_summary.csv")
    print(cluster_summary.round(2).to_string())

    names = segments.name_segments(df)
    df["Segment_Name"] = df["Cluster"].map(names)
    order = [names[c] for c in cluster_summary.sort_values("Avg_Total_Spend", ascending=False).index]

    # 5. Marketing strategy (spend, frequency, recency and cluster)
    df, spend_cut, freq_cut = segments.add_marketing_strategy(df)
    print(f"Median spend £{spend_cut:.2f}, median frequency {freq_cut:.0f}")
    marketing = segments.summarise_marketing(df)
    marketing.to_csv(REPORTS_DIR / "marketing_strategy_summary.csv", index=False)
    print(marketing.round(2).to_string(index=False))

    # 6. Alternative solution profiled next to the silhouette-selected K
    alt = df[["CustomerID", "Total_Spend", "Frequency", "Recency", "Average_Order_Value"]].copy()
    alt["Cluster"], alt_score = modeling.fit_clusters(scaled, ALTERNATIVE_K)
    alt_summary = segments.summarise_clusters(alt)
    alt_names = segments.name_alternative_segments(alt_summary)
    alt_summary.insert(0, "Segment_Name", alt_summary.index.map(alt_names))
    alt_summary["Silhouette_Score"] = alt_score
    alt_summary.to_csv(REPORTS_DIR / f"alternative_k{ALTERNATIVE_K}_summary.csv")
    alt["Segment_Name"] = alt["Cluster"].map(alt_names)
    print(f"\nAlternative K={ALTERNATIVE_K} (silhouette {alt_score:.4f}):")
    print(alt_summary.round(2).to_string())

    # 7. Figures and final outputs
    visuals.plot_clusters_2d(df)
    visuals.plot_clusters_2d(alt, filename=f"customer_clusters_2d_k{ALTERNATIVE_K}.png",
                             title=f"Alternative K={ALTERNATIVE_K} Segments")
    visuals.plot_clusters_3d(df)
    visuals.plot_segment_distribution(df, order)
    profile = visuals.plot_segment_profiles(df, order)
    profile.to_csv(REPORTS_DIR / "segment_profiles.csv")
    visuals.plot_segment_profiles(
        alt, list(alt_summary.sort_values("Avg_Total_Spend", ascending=False)["Segment_Name"]),
        filename=f"customer_segment_profiles_k{ALTERNATIVE_K}.png")

    df.to_csv(PROCESSED_DIR / "customer_segments_final.csv", index=False)
    alt.to_csv(PROCESSED_DIR / f"customer_segments_k{ALTERNATIVE_K}.csv", index=False)
    print("\nPipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path,
                        default=RAW_DATA_PATH, help="path to the raw invoice CSV")
    main(parser.parse_args().raw)
