#!/usr/bin/env python3
"""Fetch what Git does not carry: the public model weights, plus the demo map and clip.

Every file is SHA-256 checked before it is moved into place, and a file that is
already correct is not downloaded again, so the tool can simply be re-run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITES = ROOT / "地圖檔/場域"
#: Upstream downloads for the RUNTIME_ARTIFACTS.json entries the localizer cannot start without.
WEIGHT_URLS = {
    "edm-outdoor-checkpoint": (
        "https://huggingface.co/spaces/xi-li/EDM/resolve/cce956c112973032577c9f94b186e3ef1ef03880/weights/edm_outdoor.ckpt",
        "https://drive.usercontent.google.com/download?id=1Blu8cpjtKonVVf6YguQYoctycpMWH4bh&export=download&confirm=t",
    ),
    "boq-weights": (
        "https://github.com/amaralibey/Bag-of-Queries/releases/download/v1.0/resnet50_16384.pth",
    ),
}
DEMO_RELEASE = "https://github.com/1122-gggggg/wulai-sfm-localization/releases/download/demo-v1/"
DEMO_SITE_ID = "demo_riverside_20261223"
DEMO_MAP = ("demo_riverside_map.zip", "daf987e8efc053068d7c52af69e3ea46445d0b9829f67725bd9747f84699e8ce")
DEMO_VIDEO = ("demo_riverside.mp4", "a8c8c567d897db1fd9af674128c9525a42005a9fccc058311e043fe9a36aed50")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(urls: tuple[str, ...], target: Path, expected: str) -> None:
    if target.is_file() and sha256(target) == expected:
        print(f"[下載] 已有 {target.name}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    for attempt, url in enumerate(urls * 3):
        if attempt:
            time.sleep(3)
        print(f"[下載] {target.name} ← {url.split('/')[2]}", flush=True)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "sfm-setup"})
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
                while block := response.read(1 << 20):
                    out.write(block)
        except OSError as exc:
            print(f"[下載] 失敗，重試：{exc}", file=sys.stderr)
            continue
        if sha256(partial) == expected:
            os.replace(partial, target)
            return
        print("[下載] 檔案內容不符（SHA-256），重試", file=sys.stderr)
    partial.unlink(missing_ok=True)
    raise SystemExit(f"[下載] 無法下載 {target.name}；請檢查網路後重新執行")


def install_demo() -> None:
    download((DEMO_RELEASE + DEMO_VIDEO[0],), ROOT / "模擬器/測試影片" / DEMO_VIDEO[0], DEMO_VIDEO[1])
    if (SITES / DEMO_SITE_ID / "site_profile.json").is_file():
        print("[下載] 已有示範地圖")
        return
    sys.path[:0] = [str(ROOT / "控制介面程式"), str(ROOT / "控制介面程式/operator_interface")]
    from local_site_assets import LocalSitePackageProvider, extract_site_zip

    with tempfile.TemporaryDirectory(prefix=".demo-", dir=SITES) as folder:
        archive = Path(folder) / DEMO_MAP[0]
        download((DEMO_RELEASE + DEMO_MAP[0],), archive, DEMO_MAP[1])
        LocalSitePackageProvider(SITES).import_folder(extract_site_zip(archive))
    print("[下載] 示範地圖已匯入")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-demo", action="store_true", help="only fetch the model weights")
    args = parser.parse_args()
    artifacts = json.loads((ROOT / "RUNTIME_ARTIFACTS.json").read_text(encoding="utf-8"))
    for entry in artifacts["artifacts"]:
        if entry["name"] in WEIGHT_URLS:
            download(WEIGHT_URLS[entry["name"]], ROOT / entry["path"], entry["sha256"])
    if not args.no_demo:
        install_demo()


if __name__ == "__main__":
    main()
