"""Data verification and optional raw-data download.

The ready-to-use, encoded datasets needed by every experiment are committed in
this directory. Run the script with no arguments to verify their SHA-256
checksums. The large Lending Club raw files are not redistributed: their source
and the preprocessing entry points are documented in data/README.md.
"""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

CHECKSUMS = {
    "adult56_clean.csv": "160005d0a06ecf09aefb98742bc535ee4d36883bf4f28f49218c02066699aa21",
    "adult.csv": "de1b8341b65de6081d50863b9c15b90ed976e7e47322a7efc37968db98705400",
    "adult-domain.json": "734f07d75cbc2acbe711984e6db520b3e95c9c727cf448c528ce0b38347bb147",
    "nltcs.csv": "1b8f091c6e6ab2635cc96d4f19bd39a892fc48e488b0304e92077b4e67f1f89c",
    "nltcs-domain.json": "39ffb870b7085ba5f69bf3a3303190683d6bc1fd14c97abf3a1c335f40b32cc6",
    "salary.csv": "1398fa4d1c2bd28a3283cf159175adde7023bdb56a371b172224a4521102844e",
    "salary-domain.json": "735b9abf5d89dcffdc2b2504eeb8ee0622c3964f6c526c21e01d30e51e53c6d4",
    "titanic.csv": "858f614fe871d5eefacbfab5cf2d88140ebb7664c4ef0c400c40a613b7c9bc1e",
    "titanic-domain.json": "0a152b831d167648f29e4524eacceaf7ac890b286fb10ac4af242f3dd7b9185c",
}

# Optional raw Adult source from the UCI repository.
UCI_ADULT = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def verify():
    ok = True
    for name, expected in CHECKSUMS.items():
        path = HERE / name
        if not path.exists():
            print(f"MISSING  {name}")
            ok = False
            continue
        actual = sha256(path)
        good = actual == expected
        ok = ok and good
        print(f"{'OK ' if good else 'BAD'}  {name}")
    return ok


def download_adult_raw():
    target = HERE / "adult.data"
    print(f"downloading {UCI_ADULT}")
    urllib.request.urlretrieve(UCI_ADULT, target)
    print(f"saved {target}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--download-adult":
        download_adult_raw()
    else:
        raise SystemExit(0 if verify() else 1)
