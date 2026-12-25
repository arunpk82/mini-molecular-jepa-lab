"""Retrieve the pinned ESOL benchmark locally, without redistributing data."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/deepchem/deepchem/108af2176a5f876c2df1df922baadb02d647c826/datasets/delaney-processed.csv"
SHA256 = "8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189"
dest = Path("data/delaney-processed.csv")
with urlopen(URL, timeout=60) as response:
    data = response.read()
if hashlib.sha256(data).hexdigest() != SHA256:
    raise SystemExit("Data checksum mismatch; refusing to save.")
dest.parent.mkdir(exist_ok=True)
dest.write_bytes(data)
print(f"Saved verified dataset: {dest}")
