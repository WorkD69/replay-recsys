import polars as pl

STORE_PLACEHOLDERS = ["Unknown", "unknown", "NA", "N/A", "None"]


def clean(config):
    raw_dir = config["raw_dir"]
    name = config["dataset"]

    reviews = pl.scan_ndjson(
        f"{raw_dir}/{name}.jsonl",
        schema={"user_id": pl.String, "parent_asin": pl.String, "rating": pl.Float64, "timestamp": pl.Int64},
    ).collect()
    meta = pl.scan_ndjson(
        f"{raw_dir}/meta_{name}.jsonl",
        schema={"parent_asin": pl.String, "main_category": pl.String, "store": pl.String,
                "price": pl.String, "details": pl.Struct({"Brand": pl.String})},
    ).collect()

    reviews = reviews.filter(
        pl.col("user_id").is_not_null(),
        pl.col("parent_asin").is_not_null(),
        pl.col("timestamp").is_not_null(),
    )
    reviews = reviews.unique(["user_id", "parent_asin", "timestamp"])

    meta = meta.with_columns(
        brand=pl.col("details").struct.field("Brand"),
        price=pl.col("price").cast(pl.Float64, strict=False),
    ).drop("details")
    for col in ["store", "brand"]:
        meta = meta.with_columns(
            pl.when(pl.col(col).is_in(STORE_PLACEHOLDERS)).then(None).otherwise(pl.col(col)).alias(col))

    for col in ["main_category", "store", "price"]:
        if meta[col].is_null().mean() > config["max_missing_share"]:
            meta = meta.drop(col)

    if "store" in meta.columns:
        meta = meta.with_columns(pl.col("store").fill_null(pl.col("brand")).fill_null("Unknown"))
    if "main_category" in meta.columns:
        meta = meta.with_columns(pl.col("main_category").fill_null("Unknown"))
    meta = meta.drop("brand")

    events = reviews.join(meta, on="parent_asin", how="inner")

    while True:
        n = len(events)
        events = events.filter(pl.len().over("user_id") >= config["min_user_events"])
        events = events.filter(pl.len().over("parent_asin") >= config["min_item_events"])
        if len(events) == n:
            break

    return events
