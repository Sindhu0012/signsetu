import os
import pandas as pd

def out_name(path):
    return "data/keypoints/" + path.replace("/", "__").replace(" ", "_").rsplit(".", 1)[0] + ".npy"

df = pd.read_csv("data/include50_list.csv")
df["done"] = df["video_path"].apply(lambda p: os.path.exists(out_name(p)))

print(f"Extracted: {df['done'].sum()} / {len(df)} videos ({df['done'].mean()*100:.0f}%)")
per_word = df.groupby("label")["done"].agg(["sum", "count"])
per_word["missing"] = per_word["count"] - per_word["sum"]
print("\nWords with missing videos:")
print(per_word[per_word["missing"] > 0].sort_values("missing", ascending=False).to_string())
print("\nSmallest classes now:", per_word["sum"].min(), "videos (need at least 2 per word to split)")
