import sys, os, tempfile, time
import numpy as np
import pandas as pd
from remotezip import RemoteZip
from extract_keypoints import video_to_keypoints

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Firefox/120.0"}
BASE = "https://zenodo.org/records/4010759/files/{}?download=1"
PARTS = {"Adjectives": 8, "Animals": 2, "Clothes": 2, "Colours": 2, "Days_and_Time": 3,
         "Electronics": 2, "Greetings": 2, "Home": 4, "Jobs": 2, "Means_of_Transportation": 2,
         "People": 5, "Places": 4, "Pronouns": 2, "Seasons": 1, "Society": 3}
ZIPS = [f"{c}_{i}of{n}.zip" for c, n in PARTS.items() for i in range(1, n + 1)]

shard = int(sys.argv[1]) if len(sys.argv) > 1 else 0
nshards = int(sys.argv[2]) if len(sys.argv) > 2 else 1
my_zips = ZIPS[shard::nshards]

df = pd.read_csv("data/include50_list.csv")
wanted = set(df["video_path"])
os.makedirs("data/keypoints", exist_ok=True)

def out_name(path):
    return "data/keypoints/" + path.replace("/", "__").replace(" ", "_").rsplit(".", 1)[0] + ".npy"

done = 0
for zname in my_zips:
    try:
        with RemoteZip(BASE.format(zname), headers=HEADERS) as z:
            todo = [n for n in z.namelist() if n in wanted and not os.path.exists(out_name(n))]
            if not todo:
                continue
            print(f"[shard {shard}] {zname}: {len(todo)} videos to process", flush=True)
            for n in todo:
                data = None
                for attempt in range(3):
                    try:
                        data = z.read(n)
                        break
                    except Exception as e:
                        print("  retry", n, e, flush=True)
                        time.sleep(3)
                if data is None:
                    print("  SKIPPED", n, flush=True)
                    continue
                with tempfile.NamedTemporaryFile(suffix=".MOV", delete=False) as tmp:
                    tmp.write(data)
                    tmp_path = tmp.name
                arr = video_to_keypoints(tmp_path)
                os.remove(tmp_path)
                tmp_out = out_name(n)[:-4] + ".tmp.npy"
                np.save(tmp_out, arr)
                os.replace(tmp_out, out_name(n))
                done += 1
                print(f"  saved {n}  hand frames: {(np.abs(arr).sum(axis=1) > 0).sum()}/30", flush=True)
    except Exception as e:
        print(f"Problem with {zname}: {e} (rerun to continue)", flush=True)

print(f"[shard {shard}] FINISHED. New videos this run: {done}", flush=True)
