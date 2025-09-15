# %%
import pandas
import datasets

# Load data/train.jsonl and data/val.jsonl into a Dataset


def get_dataset():
    train_dataset = datasets.load_dataset(
        "json", data_files={"train": "data/train.jsonl", "validation": "data/val.jsonl"}
    )
    return train_dataset


# %%
