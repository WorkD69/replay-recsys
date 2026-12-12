import polars as pl


def add_index(df, col, new_col):
    values = df.select(col).unique().sort(col).with_columns(pl.int_range(pl.len()).alias(new_col))
    return df.join(values, on=col).drop(col)


def encode(events):
    events = add_index(events, "user_id", "user_idx")

    if "price" in events.columns:
        prices = events.select("parent_asin", "price").unique()["price"]
        q1 = prices.quantile(0.25)
        q2 = prices.quantile(0.5)
        q3 = prices.quantile(0.75)
        events = events.with_columns(
            price_bin=pl.when(pl.col("price").is_null()).then(pl.lit("unknown"))
            .when(pl.col("price") <= q1).then(pl.lit("Q1"))
            .when(pl.col("price") <= q2).then(pl.lit("Q2"))
            .when(pl.col("price") <= q3).then(pl.lit("Q3"))
            .otherwise(pl.lit("Q4"))
        )
        for label in ["Q1", "Q2", "Q3", "Q4", "unknown"]:
            events = events.with_columns((pl.col("price_bin") == label).cast(pl.Int64).alias("price_" + label))
        events = events.drop("price", "price_bin")

    events = add_index(events, "parent_asin", "item_idx")
    if "store" in events.columns:
        events = add_index(events, "store", "store_idx")
    if "main_category" in events.columns:
        events = add_index(events, "main_category", "category_idx")

    return events
