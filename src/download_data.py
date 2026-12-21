"""Download the DEAM dataset from its official site and unpack it into data/raw/.

Run from the project root:
    python src/download_data.py

About 1.4 GB. DEAM is free for non-commercial use (CC BY-NC), so do not commit the audio.
An interrupted download continues where it stopped when you run the script again.
"""
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

RAW = Path(__file__).resolve().parent.parent / "data/raw"
SITE = "https://cvml.unige.ch/databases/DEAM/"
# zip file -> folder to unpack it into
FILES = {"DEAM_Annotations.zip": RAW, "metadata.zip": RAW, "DEAM_audio.zip": RAW / "audio"}


def download(name):
    target = RAW / name
    with urllib.request.urlopen(urllib.request.Request(SITE + name, method="HEAD")) as reply:
        size = int(reply.headers["Content-Length"])
    done = target.stat().st_size if target.exists() else 0
    if done >= size:
        print(f"{name}: already downloaded")
        return target

    # Ask only for the part we do not have yet.
    request = urllib.request.Request(SITE + name, headers={"Range": f"bytes={done}-"})
    with urllib.request.urlopen(request) as reply:
        resuming = reply.status == 206          # 206 = the server agreed to send only the rest
        with open(target, "ab" if resuming else "wb") as file, tqdm(
            total=size, initial=done if resuming else 0, unit="B", unit_scale=True, desc=name
        ) as bar:
            while chunk := reply.read(1 << 20):
                file.write(chunk)
                bar.update(len(chunk))
    return target


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for name, folder in FILES.items():
        archive = download(name)
        with zipfile.ZipFile(archive) as z:
            # Skip files that are already unpacked at full size.
            todo = [m for m in z.infolist() if not m.is_dir() and not (
                (folder / m.filename).exists()
                and (folder / m.filename).stat().st_size == m.file_size)]
            for member in tqdm(todo, desc=f"unpack {name}", disable=not todo):
                z.extract(member, folder)
    print("Songs on disk:", len(list((RAW / "audio").rglob("*.mp3"))))
