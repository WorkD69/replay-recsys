import polars as pl


def split(events, config):
    t_val = events["timestamp"].quantile(config["val_quantile"])
    t_test = events["timestamp"].quantile(config["test_quantile"])

    train = events.filter(pl.col("timestamp") < t_val).with_columns(part=pl.lit("train"))
    val = events.filter((pl.col("timestamp") >= t_val) & (pl.col("timestamp") < t_test)).with_columns(part=pl.lit("val"))
    test = events.filter(pl.col("timestamp") >= t_test).with_columns(part=pl.lit("test"))

    train_users = train.select("user_id").unique()
    train_items = train.select("parent_asin").unique()
    val = val.join(train_users, on="user_id", how="semi").join(train_items, on="parent_asin", how="semi")
    test = test.join(train_users, on="user_id", how="semi").join(train_items, on="parent_asin", how="semi")

    print("train:", len(train), "val:", len(val), "test:", len(test))
    return pl.concat([train, val, test])
