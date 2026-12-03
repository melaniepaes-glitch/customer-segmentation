# Data

The raw file is not committed (45 MB). To reproduce the results:

1. Download the **Online Retail** dataset from the UCI Machine Learning Repository
   (https://archive.ics.uci.edu/dataset/352/online+retail). It contains 541,909 invoice
   lines for a UK online retailer, December 2010 - December 2011.
2. Save it as a CSV at `data/raw/data.csv` with the columns
   `InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country`
   (the file is read with `cp1252` encoding).

`data/processed/` holds the pipeline's customer-level outputs.
