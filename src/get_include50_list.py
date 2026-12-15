import pandas as pd
from huggingface_hub import list_repo_files, hf_hub_download

REPO = "ai4bharat/INCLUDE"
files = list_repo_files(REPO, repo_type="dataset")
print("Files in repo:", files)

tables = []
for f in files:
    if f.endswith((".parquet", ".csv", ".json", ".jsonl")):
        p = hf_hub_download(REPO, f, repo_type="dataset")
        if f.endswith(".parquet"):
            tables.append(pd.read_parquet(p))
        elif f.endswith(".csv"):
            tables.append(pd.read_csv(p))
        else:
            tables.append(pd.read_json(p, lines=f.endswith(".jsonl")))

df = pd.concat(tables, ignore_index=True)
print("Columns:", list(df.columns))
df50 = df[df["include_50"] == True].copy()
df50.to_csv("data/include50_list.csv", index=False)

print("\nTotal videos in INCLUDE-50:", len(df50))
print("Number of words:", df50["label"].nunique())
print()
print(df50.groupby("parent_label")["label"].nunique())
print()
print(sorted(df50["label"].unique()))
