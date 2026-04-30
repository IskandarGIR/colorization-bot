"""
download_model.py — скачивает файлы предобученной модели цветизации.

Модель: Zhang et al. «Colorful Image Colorization» (ECCV 2016)

Запустить один раз перед первым использованием бота:
    python download_model.py
"""

import ssl
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

HF_BASE = "https://huggingface.co/spaces/BilalSardar/Black-N-White-To-Color/resolve/main"

FILES = {
    "colorization_deploy_v2.prototxt": [
        f"{HF_BASE}/colorization_deploy_v2.prototxt",
        "https://raw.githubusercontent.com/richzhang/colorization/master/colorization/models/colorization_deploy_v2.prototxt",
    ],
    "colorization_release_v2.caffemodel": [
        f"{HF_BASE}/colorization_release_v2.caffemodel",
        "http://eecs.berkeley.edu/~rich.zhang/projects/2016_colorization/files/demo_v2/colorization_release_v2.caffemodel",
    ],
    "pts_in_hull.npy": [
        f"{HF_BASE}/pts_in_hull.npy",
        "https://github.com/richzhang/colorization/blob/master/colorization/resources/pts_in_hull.npy?raw=true",
    ],
}

# Отключаем проверку SSL (решает проблему с сертификатами на macOS)
SSL_CTX = ssl.create_default_context()
SSL_CTX.check_hostname = False
SSL_CTX.verify_mode = ssl.CERT_NONE

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def download_url(url: str, dest: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, context=SSL_CTX) as resp, \
                open(dest, "wb") as f:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            while chunk := resp.read(1024 * 256):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    mb = downloaded // 1_048_576
                    print(f"\r    {pct:.1f}%  ({mb} МБ из {total // 1_048_576} МБ)", end="", flush=True)
        print()
        return True
    except Exception as e:
        print(f"\n    ✗ {e}")
        if dest.exists():
            dest.unlink()
        return False


def download(name: str, urls: list) -> None:
    dest = MODELS_DIR / name
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  ✓ {name} уже есть, пропускаем")
        return

    print(f"  ↓ {name}")
    for url in urls:
        print(f"    {url}")
        if download_url(url, dest):
            size_mb = dest.stat().st_size / 1_048_576
            print(f"  ✓ готово ({size_mb:.1f} МБ)\n")
            return

    print(f"  ✗ Не удалось скачать {name}. Скачайте вручную и положите в models/\n")


if __name__ == "__main__":
    print("Скачиваем файлы модели Zhang et al. colorization...\n")
    for name, urls in FILES.items():
        download(name, urls)
    print("Готово! Запускай бота: python bot.py")
