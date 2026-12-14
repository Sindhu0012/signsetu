from datasets import load_dataset

ds = load_dataset("ai4bharat/INCLUDE")
split = list(ds.keys())[0]
df = ds[split].to_pandas()

df50 = df[df["include_50"] == True].copy()
df50.to_csv("data/include50_list.csv", index=False)

print("Total videos in INCLUDE-50:", len(df50))
print("Number of words:", df50["label"].nunique())
print()
print(df50.groupby("parent_label")["label"].nunique())
print()
print(sorted(df50["label"].unique()))
