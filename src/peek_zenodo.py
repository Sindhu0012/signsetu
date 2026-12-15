import requests
from remotezip import RemoteZip

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Firefox/120.0"}
url = "https://zenodo.org/records/4010759/files/Greetings_1of2.zip?download=1"

r = requests.get(url, headers={**HEADERS, "Range": "bytes=0-99"}, timeout=30, allow_redirects=True)
print("Direct link status:", r.status_code)
if r.status_code not in (200, 206):
    raise SystemExit("Blocked. Tell Claude this number.")

with RemoteZip(url, headers=HEADERS) as z:
    names = [n for n in z.namelist() if not n.endswith("/")]
    print("Videos inside Greetings_1of2.zip:", len(names))
    for n in names[:8]:
        print("  ", n)
