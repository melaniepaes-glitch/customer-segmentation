# Customer Segmentation for an E-commerce Platform (K-Means)

Segments the customers of a UK online retailer by purchasing behaviour (recency, frequency, monetary value) using K-Means, and turns the segments into marketing recommendations.

**Dataset:** UCI Online Retail, 541,909 invoice lines, Dec 2010 - Dec 2011 (see [data/README.md](data/README.md)).


![Customer segments: spend vs frequency (log scales)](visuals/customer_clusters_2d.png)



## Key findings

- 4,338 customers with a CustomerID remain after cleaning.
- K was chosen on evidence (elbow + silhouette for K = 2..10); K = 2 has the highest silhouette (0.4325).
- **38.45% of customers (1,668) generate 85.13% of revenue** (£7.57M of £8.89M).
- An alternative K = 4 solution (silhouette 0.333) is profiled alongside, separating frequent/recent high spenders (16.6% of customers, 64.7% of revenue) from lapsed ones - see `reports/alternative_k4_summary.csv`.
- Revenue excludes returns and cancellations.

## Method

1. **Clean:** drop rows without CustomerID, cancelled invoices ("C" prefix), non-positive quantity/price, exact duplicates.
2. **Features:** Total_Spend, Frequency (distinct invoices), Recency (days from one day after the last invoice).
3. **Transform:** `log1p` then standardise. Extreme customers are kept on purpose (genuine, important buyers).
4. **Model:** K-Means, `random_state=42`, `n_init=10`.
5. **Marketing rules:** spend and frequency medians, a 90-day lapsed threshold (recency) and cluster membership. Lapsed high spenders go to reactivation; VIP requires the high-value cluster.

## Run it

```bash
python -m venv customer_segmentation_venv 
.\customer_segmentation_venv\Scripts\activate
pip install -r requirements.txt
# place the raw CSV at data/raw/data.csv (see data/README.md)
python run_pipeline.py
pytest
```

All charts and tables are written to disk (no windows open).

## Layout

```
run_pipeline.py          entry point
segmentation/            config, data (clean + RFM), modeling, segments, visuals
tests/                   pytest checks for cleaning, RFM, scaling, marketing rules
data/raw/                raw CSV (git-ignored)   data/processed/   customer-level outputs
reports/                 summary tables          visuals/          figures
```

## Limitations

Silhouette 0.43 means meaningful but imperfect separation; the lapsed threshold and medians are heuristics to validate with randomised control groups before scaling any campaign.
