"""Download NASA GISTEMP data using the Python standard library.

Existing downloads are reused only when their recorded SHA-256 agrees.
Use --refresh to download the latest dataset revision.
"""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import Request, urlopen


URL = "https://data.giss.nasa.gov/pub/gistemp/gistemp1200_GHCNv4_ERSSTv5.nc.gz"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TARGET = DATA / "gistemp1200_GHCNv4_ERSSTv5.nc"
RECORD = DATA / "provenance.json"


def sha256(path):
    """Return the SHA-256 of a file without reading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_netcdf(path):
    """Reject empty files and non-NetCDF responses, including HTML errors."""
    with path.open("rb") as stream:
        magic = stream.read(8)
    if path.stat().st_size < 1024 or not (
        magic[:4] in (b"CDF\x01", b"CDF\x02", b"CDF\x05")
        or magic == b"\x89HDF\r\n\x1a\n"
    ):
        raise ValueError("Download is not a recognized NetCDF file")


def download(refresh=False):
    """Reuse verified local data or validate and atomically save a new download."""
    DATA.mkdir(exist_ok=True)
    if TARGET.exists() and not refresh:
        validate_netcdf(TARGET)
        if not RECORD.exists():
            raise ValueError("Existing data lack provenance; use --refresh")
        record = json.loads(RECORD.read_text(encoding="utf-8"))
        if sha256(TARGET) != record["sha256_netcdf"]:
            raise ValueError("Checksum mismatch; use --refresh to download again")
        print("Reusing verified local file:", TARGET.name)
        return

    archive = DATA / (TARGET.name + ".gz.part")
    temporary = DATA / (TARGET.name + ".part")
    record_temp = DATA / "provenance.json.tmp"
    try:
        request = Request(URL, headers={"User-Agent": "EAPS507-university-analysis/1.0"})
        with urlopen(request, timeout=120) as response, archive.open("wb") as stream:
            if response.status != 200:
                raise ValueError(f"Unexpected HTTP status {response.status}")
            headers = dict(response.headers)
            shutil.copyfileobj(response, stream)
            expected = response.headers.get("Content-Length")
        if expected and archive.stat().st_size != int(expected):
            raise ValueError("Incomplete HTTP download")
        # Reading through EOF checks the gzip CRC as well as decompression.
        with gzip.open(archive, "rb") as source, temporary.open("wb") as stream:
            shutil.copyfileobj(source, stream)
        validate_netcdf(temporary)
        retrieved = datetime.now(timezone.utc).isoformat()
        record = {
            "product": "GISTEMP v4 Land-Ocean Temperature Index, ERSSTv5, 1200 km smoothing",
            "source_page": "https://data.giss.nasa.gov/gistemp/data_v4.html",
            "download_url": URL,
            "retrieved_utc": retrieved,
            "local_filename": TARGET.name,
            "sha256_netcdf": sha256(temporary),
            "sha256_download_gzip": sha256(archive),
            "netcdf_bytes": temporary.stat().st_size,
            "http_last_modified": headers.get("Last-Modified"),
            "http_etag": headers.get("ETag"),
            "citation": "GISTEMP Team, 2026: GISS Surface Temperature Analysis (GISTEMP), version 4. NASA Goddard Institute for Space Studies. https://data.giss.nasa.gov/gistemp/ (access date: retrieved_utc).",
            "publication": "Lenssen et al. (2024), A GISTEMPv4 observational uncertainty ensemble, JGR Atmospheres 129, e2023JD040179. doi:10.1029/2023JD040179",
        }
        record_temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        temporary.replace(TARGET)
        record_temp.replace(RECORD)
        print(json.dumps(record, indent=2))
    finally:
        for path in (archive, temporary, record_temp):
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Explicitly replace local data with NASA's current revision")
    args = parser.parse_args()
    download(refresh=args.refresh)
