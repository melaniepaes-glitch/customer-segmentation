"""Loading, cleaning and RFM feature construction."""
import pandas as pd

from .config import RAW_DATA_PATH


def load_raw(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw UCI Online Retail invoice lines."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the UCI Online Retail dataset and "
            "save it there (see data/README.md)."
        )
    return pd.read_csv(
        path,
        encoding="cp1252",
        dtype={"InvoiceNo": str, "StockCode": str},
        low_memory=False,
    )


def clean_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep valid, completed purchases that belong to a known customer.

    Removes rows without a CustomerID, cancelled invoices (prefixed "C"),
    zero or negative quantity/price, and exact duplicates.
    """
    df = raw.dropna(subset=["CustomerID"]).copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate", "Quantity", "UnitPrice"])

    not_cancelled = ~df["InvoiceNo"].astype(str).str.upper().str.startswith("C")
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0) & not_cancelled]
    df = df.drop_duplicates().copy()
    df["Total_Amount"] = df["Quantity"] * df["UnitPrice"]
    return df


def build_rfm(transactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transactions to one row per customer.

    Recency is measured from one day after the final invoice; frequency is
    the number of distinct invoices (not invoice lines).
    """
    reference_date = transactions["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)

    rfm = (
        transactions.groupby("CustomerID")
        .agg(
            Total_Spend=("Total_Amount", "sum"),
            Frequency=("InvoiceNo", "nunique"),
            Last_Purchase=("InvoiceDate", "max"),
        )
        .reset_index()
    )
    rfm["Recency"] = (reference_date - rfm["Last_Purchase"].dt.normalize()).dt.days
    rfm["Average_Order_Value"] = rfm["Total_Spend"] / rfm["Frequency"]
    rfm["CustomerID"] = rfm["CustomerID"].astype(int)

    valid = (rfm["Total_Spend"] >= 0) & (rfm["Frequency"] > 0) & (rfm["Recency"] >= 0)
    return rfm[valid].reset_index(drop=True)
