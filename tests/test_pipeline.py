import pandas as pd

from segmentation import data, modeling, segments


def _raw():
    return pd.DataFrame({
        "InvoiceNo": ["1", "1", "2", "C3", "4", "5", "6"],
        "StockCode": ["a"] * 7,
        "Description": ["x"] * 7,
        "Quantity": [2, 3, 1, -1, 0, 4, 2],
        "InvoiceDate": ["12/1/2010 8:00", "12/1/2010 8:00", "12/5/2010 9:00",
                        "12/6/2010 9:00", "12/7/2010 9:00", "12/9/2010 9:00",
                        "12/9/2010 9:00"],
        "UnitPrice": [1.0, 2.0, 10.0, 5.0, 3.0, 1.0, 1.0],
        "CustomerID": [1, 1, 1, 1, 1, 2, None],
        "Country": ["UK"] * 7,
    })


def test_cleaning_drops_invalid_rows():
    clean = data.clean_transactions(_raw())
    assert len(clean) == 4  # cancelled, zero qty and missing customer removed
    assert (clean["Total_Amount"] > 0).all()


def test_rfm_values():
    rfm = data.build_rfm(data.clean_transactions(_raw())).set_index("CustomerID")
    assert rfm.loc[1, "Total_Spend"] == 18.0
    assert rfm.loc[1, "Frequency"] == 2  # distinct invoices, not lines
    assert rfm.loc[2, "Recency"] == 1    # reference date = last invoice + 1 day
    assert rfm.loc[1, "Recency"] == 5


def test_scaling_is_standardised():
    df = pd.DataFrame({"Total_Spend": [10, 100, 1000, 5000], "Frequency": [1, 2, 5, 20],
                       "Recency": [300, 100, 30, 2]})
    scaled = modeling.scale_features(df)
    assert abs(scaled.mean()) < 1e-9 and abs(scaled.std() - 1) < 1e-9


def _row(spend, freq, rec, seg):
    return pd.Series({"Total_Spend": spend, "Frequency": freq, "Recency": rec, "Segment_Name": seg})


def test_recent_high_cluster_customer_is_not_reactivation():
    s = segments.assign_marketing_strategy(_row(500, 2, 4, "High-Value Customers"), 668.57, 2)
    assert s != "Reactivation and Personalized Promotions"


def test_lapsed_big_spender_is_reactivation():
    s = segments.assign_marketing_strategy(_row(77183, 1, 326, "High-Value Customers"), 668.57, 2)
    assert s == "Reactivation and Personalized Promotions"


def test_vip_requires_high_value_cluster():
    s = segments.assign_marketing_strategy(_row(900, 5, 10, "Lower-Value Customers"), 668.57, 2)
    assert s != "VIP Rewards and Exclusive Offers"
