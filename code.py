import os

import polars as pl
import yaml

from preprocessing.clean import clean
from preprocessing.encode import encode
from preprocessing.split import split

with open("config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

events = clean(config)
events = split(events, config)
events = encode(events)

folder = f"{config['processed_dir']}/{config['dataset']}"
os.makedirs(folder, exist_ok=True)
for part in ["train", "val", "test"]:
    df = events.filter(pl.col("part") == part).drop("part")
    df.sort("user_idx", "timestamp", "item_idx").write_parquet(f"{folder}/{part}.parquet")
