"""Prepare local CSVs from UCI Online Retail and the fashion catalog Parquet."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pyarrow.parquet as pq

RETAIL_COLUMNS = {
    "InvoiceNo": "order_id", "StockCode": "product_id", "Description": "product_name",
    "Quantity": "quantity", "InvoiceDate": "order_date", "UnitPrice": "unit_price",
    "CustomerID": "customer_id", "Country": "country",
}
CATALOG_COLUMNS = [
    "id", "gender", "masterCategory", "subCategory", "articleType", "baseColour",
    "season", "year", "usage", "productDisplayName", "image",
]


def prepare_transactions(source, target):
    with ZipFile(source) as archive:
        members = [name for name in archive.namelist() if name.endswith(".xlsx")]
        if len(members) != 1:
            raise ValueError("Expected one Excel workbook in the UCI archive.")
        with archive.open(members[0]) as workbook:
            retail = pd.read_excel(workbook, usecols=list(RETAIL_COLUMNS), engine="openpyxl")
    retail.rename(columns=RETAIL_COLUMNS).to_csv(target / "transactions.csv", index=False)


def prepare_catalog(source, target, limit):
    images = target / "images"
    images.mkdir(exist_ok=True)
    rows = []
    for batch in pq.ParquetFile(source).iter_batches(batch_size=256, columns=CATALOG_COLUMNS):
        for item in batch.to_pylist():
            image = item.pop("image")
            if not image or not image.get("bytes"):
                continue
            image_path = Path("images") / f"{int(item['id'])}.jpg"
            (target / image_path).write_bytes(image["bytes"])
            item["image_path"] = image_path.as_posix()
            rows.append(item)
            if len(rows) == limit:
                break
        if len(rows) == limit:
            break
    if len(rows) < limit:
        raise ValueError(f"Only {len(rows)} usable catalog images found.")
    pd.DataFrame(rows).rename(columns={"productDisplayName": "product_name"}).to_csv(
        target / "catalog.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("retail_zip", type=Path)
    parser.add_argument("catalog_parquet", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--limit", type=int, default=1200)
    arguments = parser.parse_args()
    if arguments.limit < 1000:
        parser.error("at least 1,000 catalog rows are required")
    arguments.output.mkdir(parents=True, exist_ok=True)
    prepare_transactions(arguments.retail_zip, arguments.output)
    prepare_catalog(arguments.catalog_parquet, arguments.output, arguments.limit)


if __name__ == "__main__":
    main()
