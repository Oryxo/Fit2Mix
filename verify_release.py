"""Verify the distributed file hashes without importing optional dependencies."""
import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    count = 0
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = root / name
        if not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError("Missing or invalid release file: " + name)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError("Checksum mismatch: " + name)
        count += 1
    print(f"Verified {count} release files")


if __name__ == "__main__":
    main()
