import hashlib
from pathlib import Path
from urllib.request import urlopen

from pipeline.config import DATA_SHA256, DATA_URL


def main():
    with urlopen(DATA_URL, timeout=60) as response:
        content = response.read()
    actual = hashlib.sha256(content).hexdigest()
    if actual != DATA_SHA256:
        raise ValueError(f"Dataset SHA-256 mismatch: {actual}")
    path = Path("data/raw/telco.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    print(f"{path}: {len(content)} bytes, SHA-256 {actual}")


if __name__ == "__main__":
    main()
