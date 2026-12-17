"""Clean retail data and derive reproducible exploratory and RFM features."""
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pandas as pd


class DataAnalyzer:
    def __init__(self, data_path):
        self.data_path = Path(data_path)
        self.df = None

    def load_data(self, dates=()):
        frame = pd.read_csv(self.data_path)
        for column in dates:
            frame[column] = pd.to_datetime(frame[column], errors="coerce", format="mixed")
        self.df = frame
        return frame.copy()

    def handle_missing_values(self, columns, group_col, strategy="median"):
        if strategy not in {"median", "mean", "mode"}:
            raise ValueError("strategy must be 'median', 'mean' or 'mode'")
        values = self.df[list(columns)]
        if strategy == "mode":
            for column in values:
                counts = self.df.groupby([group_col, column]).size().sort_values(ascending=False)
                modes = counts.reset_index(name="count").drop_duplicates(group_col).set_index(group_col)
                self.df[column] = self.df[column].fillna(self.df[group_col].map(modes[column]))
            return self.df.copy()
        by_group = self.df.groupby(group_col, dropna=False)[list(columns)].transform(strategy)
        self.df[values.columns] = values.fillna(by_group).fillna(values.agg(strategy))
        return self.df.copy()

    def detect_outliers(self, column, threshold=1.5):
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and non-negative")
        values = self.df[column]
        q1, q3 = values.quantile([0.25, 0.75])
        distance = threshold * (q3 - q1)
        return values.lt(q1 - distance) | values.gt(q3 + distance)

    def add_text_features(self, product_col="product_name"):
        text = self.df[product_col].astype("string")
        self.df["name_word_count"] = text.str.findall(r"\S+").str.len().astype("Float64")
        self.df["name_length"] = text.str.len().astype("Float64")
        return self.df.copy()

    def add_image_features(self, image_col="image_path"):
        paths = self.df[image_col]
        # Load each file separately, then calculate both statistics over the entire batch.
        images = []
        for path in paths:
            image = mpimg.imread(self.data_path.parent / path)
            if image.ndim == 2:
                image = np.repeat(image[..., None], 3, axis=2)
            if image.ndim != 3 or image.shape[2] < 3:
                raise ValueError(f"Expected RGB image: {path}")
            pixels = image[..., :3].astype(np.float64)
            if np.issubdtype(image.dtype, np.integer):
                pixels /= np.iinfo(image.dtype).max
            images.append(pixels)
        height = max(image.shape[0] for image in images)
        width = max(image.shape[1] for image in images)
        batch = np.full((len(images), height, width, 3), np.nan)
        for index, pixels in enumerate(images):
            batch[index, :pixels.shape[0], :pixels.shape[1]] = pixels
        self.df["image_mean"] = np.nanmean(batch, axis=(1, 2, 3))
        self.df["image_std"] = np.nanstd(batch, axis=(1, 2, 3))
        return self.df.copy()

    def summarize(self, columns):
        return self.df[list(columns)].describe().T[
            ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
        ]

    def calculate_rfm(
        self, customer_col="customer_id", date_col="order_date", amount_col="amount",
        order_col=None, reference_date=None
    ):
        columns = [customer_col, date_col, amount_col]
        if order_col is not None:
            columns.append(order_col)
        purchases = self.df[columns].dropna()
        purchases = purchases.loc[purchases[amount_col].gt(0)]
        if purchases.empty:
            raise ValueError("RFM requires at least one valid purchase.")
        last_day = purchases[date_col].max().normalize()
        reference = last_day if reference_date is None else pd.Timestamp(reference_date).normalize()
        if reference < last_day:
            raise ValueError("Reference date precedes the last purchase.")
        grouped = purchases.groupby(customer_col)
        rfm = grouped.agg(last=(date_col, "max"), monetary=(amount_col, "sum"))
        rfm["recency"] = (reference - rfm.pop("last").dt.normalize()).dt.days
        rfm["frequency"] = grouped.size() if order_col is None else grouped[order_col].nunique()
        # Percentile scoring assigns equal scores to ties and works when quantile edges repeat.
        for metric, ascending in (("recency", False), ("frequency", True), ("monetary", True)):
            rank = rfm[metric].rank(method="average", pct=True, ascending=ascending)
            rfm[metric[0].upper() + "_score"] = np.ceil(rank * 5).astype(int)
        rfm["segment"] = np.select(
            [rfm["R_score"] <= 2,
             (rfm["R_score"] >= 4) & (rfm["F_score"] >= 4) & (rfm["M_score"] >= 4),
             (rfm["R_score"] >= 4) & (rfm["frequency"] == 1),
             rfm["F_score"] >= 4],
            ["At risk", "VIP", "New", "Loyal"],
            default="Other",
        )
        return rfm
