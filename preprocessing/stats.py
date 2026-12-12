import polars as pl
import yaml

with open("config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

folder = f"{config['processed_dir']}/{config['dataset']}"
print("Датасет:", config["dataset"])

for part in ["train", "val", "test"]:
    df = pl.read_parquet(f"{folder}/{part}.parquet")

    seq_len = df.group_by("user_idx").agg(pl.len().alias("n"))["n"]
    popularity = df.group_by("item_idx").agg(pl.len().alias("n"))["n"].sort(descending=True)
    n_top = len(popularity) // 10
    top10 = popularity.head(n_top).sum() / popularity.sum()

    print(f"\n=== {part} ===")
    print("Пользователей:", df["user_idx"].n_unique())
    print("Товаров:", df["item_idx"].n_unique())
    print(f"Длина последовательности: среднее {seq_len.mean():.2f}, медиана {seq_len.median()}, "
          f"мин {seq_len.min()}, макс {seq_len.max()}")
    print(f"Популярность товаров: среднее {popularity.mean():.2f}, медиана {popularity.median()}, "
          f"макс {popularity.max()}")
    print(f"Доля взаимодействий у топ-10% товаров: {top10:.1%}")
    print(f"Доля товаров с одним взаимодействием: {(popularity == 1).mean():.1%}")
