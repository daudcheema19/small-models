"""Place names used for masking, from GeoNames (CC BY 4.0). Run: uv run python -m dialect.gazetteer
Writes dialect/places.txt: single words from the names of towns and regions in the eight countries."""
import io
import re
import zipfile
from pathlib import Path

import requests

ISO = {"US", "GB", "CA", "AU", "NZ", "IE", "IN", "ZA"}
# Ordinary words that are also parts of place names; masking them at the start of a sentence would lose real text.
COMMON = set("""the and new old north south east west great little upper lower saint port fort mount lake river hill hills bay beach
park city town village green white black red blue grand big long high point center centre central bridge ford field fields wood woods
spring springs valley island isle falls rock rocks sand sands stone church market mill mills forest garden gardens grove heights
hope harbour harbor house hot home cross creek college county district state union liberty independence reading bath sale of on in at
by under over to upon with view villa royal king queen prince best battle deal rugby ash barking bury diss hook hove hull hyde
sandwich ware wells wing wick yell nelson normal enterprise why truth or consequences moscow opportunity surprise welcome young
summit sun sunrise sunset many many's most much more may march bend bell price rice ring rose sea ship sky star sugar table winter
summer orange lemon media commerce industry defiance energy fair friend friendship happy ideal joy justice lucky mission nice
orient palm paradise pleasant plain plains plenty power progress prosper providence rich safety speed success superior temple
tomorrow triangle trout universal vista vulcan war west wise won yellow zero early effort eagle eight nine ten first""".split())


def words(name):
    return [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿĀ-ſ]+", name)]


def main():
    out = set()
    raw = requests.get("https://download.geonames.org/export/dump/cities5000.zip", timeout=120).content
    for line in zipfile.ZipFile(io.BytesIO(raw)).read("cities5000.txt").decode().splitlines():
        c = line.split("\t")
        if c[8] in ISO:
            out.update(words(c[1])), out.update(words(c[2]))
    for line in requests.get("https://download.geonames.org/export/dump/admin1CodesASCII.txt", timeout=60).text.splitlines():
        c = line.split("\t")
        if c[0].split(".")[0] in ISO:
            out.update(words(c[1])), out.update(words(c[2]))
    out = sorted(w for w in out if len(w) >= 4 and w not in COMMON)
    Path("dialect/places.txt").write_text("\n".join(out) + "\n")
    print(len(out))


if __name__ == "__main__":
    main()
