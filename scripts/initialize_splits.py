"""Initialize local manifests from a fresh Module 1 preparation."""
import shutil
import hashlib
from src.paths import PREPARED, SPLITS, DEAM_WINDOWS, EMOPIA_CLIPS, PREPROCESSING_SUMMARY


def fingerprint(path):
    return hashlib.sha256(path.read_text(encoding="utf-8-sig").encode()).hexdigest()


def main():
    pairs = [(PREPARED / "deam.csv", DEAM_WINDOWS),
             (PREPARED / "emopia.csv", EMOPIA_CLIPS),
             (PREPARED / "summary.json", PREPROCESSING_SUMMARY)]
    expected = {PREPARED / "deam.csv": "aca4a84f90edd00aed7148d8dce01053e60ee7de0f91c84e79bbcdc90bcfe6cb",
                PREPARED / "emopia.csv": "189b0f32050665681bbd920cf37b2b7ac4fa3665115c76e7d96dbf4475c07a4f"}
    for path, digest in expected.items():
        if fingerprint(path) != digest:
            raise ValueError(f"Prepared manifest differs from the frozen project: {path.name}")
    for src, dst in pairs:
        if not src.is_file():
            raise FileNotFoundError(src)
        if dst.exists() and dst.read_bytes() != src.read_bytes():
            raise FileExistsError(f"Refusing to replace {dst}")
    SPLITS.mkdir(parents=True, exist_ok=True)
    for src, dst in pairs:
        if not dst.exists():
            shutil.copyfile(src, dst)
    from src.symbolic.splits import prepare
    prepare(print)
    if fingerprint(SPLITS / "emopia_splits.csv") != "ecb4e039c7d2712fff65b12e7f32c889a933e58a376f4f310ac7428333c53e49":
        raise ValueError("EMOPIA partition differs from the frozen project. Review before training.")


if __name__ == "__main__":
    main()
