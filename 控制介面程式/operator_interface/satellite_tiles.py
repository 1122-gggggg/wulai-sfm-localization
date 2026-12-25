"""Asynchronous Web Mercator (EPSG:3857) satellite imagery tile engine."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import math
from pathlib import Path
import threading
import time
from typing import Callable
import urllib.request

from PIL import Image, ImageDraw

TILE_SIZE = 256
MAX_MERCATOR_LAT = 85.05112878
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "執行環境" / "map_tiles_cache"
_NEGATIVE_CACHE_TTL_S = 30.0
_MAX_MEMORY_TILES = 256
_USER_AGENT = "ANAFI-ArduPilot-GPS-Planner/1.0"


@dataclass(frozen=True)
class TileProvider:
    """Configuration for a Web Mercator XYZ/WMTS raster tile source."""

    key: str
    label: str
    url_template: str | None
    min_zoom: int
    max_zoom: int


TILE_PROVIDERS: dict[str, TileProvider] = {
    "nlsc_photo_mix": TileProvider(
        key="nlsc_photo_mix",
        label="台灣 NLSC 正射+路名 (最高精度 ~0.25–1m)",
        url_template="https://wmts.nlsc.gov.tw/wmts/PHOTO_MIX/default/GoogleMapsCompatible/{z}/{y}/{x}",
        min_zoom=7,
        max_zoom=19,
    ),
    "nlsc_photo2": TileProvider(
        key="nlsc_photo2",
        label="台灣 NLSC 純正射影像 (最高精度 ~0.25–1m)",
        url_template="https://wmts.nlsc.gov.tw/wmts/PHOTO2/default/GoogleMapsCompatible/{z}/{y}/{x}",
        min_zoom=7,
        max_zoom=19,
    ),
    "esri_imagery": TileProvider(
        key="esri_imagery",
        label="Esri 全球衛星圖 (外海箱網穩定覆蓋)",
        url_template="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        min_zoom=1,
        max_zoom=19,
    ),
    "google_hybrid": TileProvider(
        key="google_hybrid",
        label="Google 衛星混合圖 (全球／外海)",
        url_template="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
        min_zoom=1,
        max_zoom=20,
    ),
    "none": TileProvider(
        key="none",
        label="無底圖 (純黑網格)",
        url_template=None,
        min_zoom=1,
        max_zoom=20,
    ),
}

PROVIDER_OPTIONS: tuple[tuple[str, str], ...] = tuple(
    (p.key, p.label) for p in TILE_PROVIDERS.values()
)


def provider_key_from_label(label: str) -> str:
    """Resolve a provider key from either its display label or raw key."""
    if label in TILE_PROVIDERS:
        return label
    for key, provider in TILE_PROVIDERS.items():
        if provider.label == label:
            return key
    return "nlsc_photo_mix"


def clamp_lat(lat_deg: float) -> float:
    return max(-MAX_MERCATOR_LAT, min(MAX_MERCATOR_LAT, float(lat_deg)))


def lat_lon_to_world_px(lat_deg: float, lon_deg: float, zoom: float) -> tuple[float, float]:
    """Project WGS84 (lat, lon) to EPSG:3857 pixel coordinates at the given zoom."""
    lat_c = clamp_lat(lat_deg)
    lon_c = ((float(lon_deg) + 180.0) % 360.0) - 180.0
    world_size = TILE_SIZE * (2.0 ** float(zoom))
    x = (lon_c + 180.0) / 360.0 * world_size
    sin_lat = math.sin(math.radians(lat_c))
    sin_lat = max(-0.9999999999, min(0.9999999999, sin_lat))
    y = (0.5 - math.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * math.pi)) * world_size
    return (x, y)


def world_px_to_lat_lon(wx: float, wy: float, zoom: float) -> tuple[float, float]:
    """Inverse EPSG:3857 projection from world pixel coordinates back to WGS84 (lat, lon)."""
    world_size = TILE_SIZE * (2.0 ** float(zoom))
    lon = (float(wx) / world_size) * 360.0 - 180.0
    lon = ((lon + 180.0) % 360.0) - 180.0
    n = math.pi - (2.0 * math.pi * float(wy)) / world_size
    lat = math.degrees(math.atan(math.sinh(n)))
    return (clamp_lat(lat), lon)


def meters_per_pixel(lat_deg: float, zoom: float) -> float:
    """Ground sample distance (m/px) for EPSG:3857 at the given latitude and zoom."""
    cos_lat = max(0.05, math.cos(math.radians(clamp_lat(lat_deg))))
    return 156543.03392 * cos_lat / (2.0 ** float(zoom))


def lat_lon_to_tile_xy(lat_deg: float, lon_deg: float, zoom: int) -> tuple[int, int]:
    """Return integer slippy-map tile indices (x, y) for WGS84 coordinates at zoom."""
    z = max(0, int(zoom))
    n = 1 << z
    wx, wy = lat_lon_to_world_px(lat_deg, lon_deg, z)
    tx = max(0, min(n - 1, int(math.floor(wx / TILE_SIZE))))
    ty = max(0, min(n - 1, int(math.floor(wy / TILE_SIZE))))
    return (tx, ty)


def _make_fallback_tile() -> Image.Image:
    img = Image.new("RGB", (TILE_SIZE, TILE_SIZE), (14, 18, 24))
    draw = ImageDraw.Draw(img)
    for offset in range(0, TILE_SIZE, 64):
        draw.line((offset, 0, offset, TILE_SIZE), fill=(26, 33, 44), width=1)
        draw.line((0, offset, TILE_SIZE, offset), fill=(26, 33, 44), width=1)
    return img


class SatelliteTileManager:
    """Thread-safe async tile fetcher with memory LRU + persistent disk cache."""

    def __init__(
        self,
        *,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        enable_network: bool = True,
        on_tile_ready: Callable[[], None] | None = None,
        max_workers: int = 4,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.enable_network = bool(enable_network)
        self.on_tile_ready = on_tile_ready
        self._lock = threading.Lock()
        self._memory: OrderedDict[tuple[str, int, int, int], Image.Image] = OrderedDict()
        self._inflight: set[tuple[str, int, int, int]] = set()
        self._failed_until: dict[tuple[str, int, int, int], float] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)), thread_name_prefix="sat-tile"
        )
        self._closed = False
        self._network_blocked = False
        self._revision = 0
        self._fallback_tile = _make_fallback_tile()

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    @property
    def network_blocked(self) -> bool:
        with self._lock:
            return self._network_blocked

    def _disk_path(self, provider_key: str, z: int, x: int, y: int) -> Path:
        return self.cache_dir / provider_key / str(z) / str(x) / f"{y}.img"

    def _put_memory(self, key: tuple[str, int, int, int], img: Image.Image) -> None:
        self._memory[key] = img
        self._memory.move_to_end(key)
        while len(self._memory) > _MAX_MEMORY_TILES:
            self._memory.popitem(last=False)
        self._revision += 1

    def _load_from_disk(self, key: tuple[str, int, int, int]) -> Image.Image | None:
        path = self._disk_path(*key)
        if not path.is_file():
            return None
        try:
            with Image.open(path) as opened:
                img = opened.convert("RGB")
                if img.size != (TILE_SIZE, TILE_SIZE):
                    img = img.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
                return img
        except Exception:
            try:
                path.unlink()
            except OSError:
                pass
            return None

    def _decode_and_cache(self, key: tuple[str, int, int, int], raw: bytes) -> Image.Image:
        provider_key, z, x, y = key
        with Image.open(io.BytesIO(raw)) as opened:
            img = opened.convert("RGB")
            if img.size != (TILE_SIZE, TILE_SIZE):
                img = img.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BILINEAR)
        disk_path = self._disk_path(provider_key, z, x, y)
        disk_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = disk_path.with_suffix(".tmp")
        tmp_path.write_bytes(raw)
        tmp_path.replace(disk_path)
        return img

    def _finish_download(
        self,
        key: tuple[str, int, int, int],
        loaded_img: Image.Image | None,
        *,
        blocked: bool,
    ) -> None:
        notify = False
        with self._lock:
            self._inflight.discard(key)
            if blocked:
                self._network_blocked = True
            if loaded_img is not None:
                self._failed_until.pop(key, None)
                self._put_memory(key, loaded_img)
                notify = True
            else:
                self._failed_until[key] = time.monotonic() + _NEGATIVE_CACHE_TTL_S

        if notify and self.on_tile_ready is not None and not self._closed:
            try:
                self.on_tile_ready()
            except Exception:
                pass

    def _download_worker(self, key: tuple[str, int, int, int], url: str) -> None:
        loaded_img: Image.Image | None = None
        blocked = False
        try:
            if not url.startswith("https://"):
                raise ValueError("Tile URL must use https://")
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=8.0) as resp:  # nosec B310
                if getattr(resp, "status", 200) == 200:
                    loaded_img = self._decode_and_cache(key, resp.read())
        except PermissionError:
            # network_policy.install_network_guard denied outbound network; fall back offline.
            blocked = True
            loaded_img = None
        except Exception:
            loaded_img = None
        self._finish_download(key, loaded_img, blocked=blocked)

    def _queue_tile_download(
        self, key: tuple[str, int, int, int], provider: TileProvider
    ) -> None:
        if not self.enable_network or self._closed or provider.url_template is None:
            return
        now = time.monotonic()
        with self._lock:
            if self._closed or self._network_blocked or key in self._inflight:
                return
            failed_until = self._failed_until.get(key)
            if failed_until is not None and now < failed_until:
                return
            self._inflight.add(key)
            _, z, x_wrapped, y = key
            url = provider.url_template.format(z=z, x=x_wrapped, y=y)
            self._executor.submit(self._download_worker, key, url)

    def get_tile(
        self,
        provider_key: str,
        z: int,
        x: int,
        y: int,
        *,
        queue_download: bool = True,
    ) -> Image.Image | None:
        """Return cached tile immediately or queue background download and return None."""
        provider = TILE_PROVIDERS.get(provider_key)
        if provider is None or provider.url_template is None:
            return None
        if not (provider.min_zoom <= z <= provider.max_zoom):
            return None
        n = 1 << z
        if not (0 <= y < n):
            return None
        key = (provider_key, z, x % n, y)

        with self._lock:
            if key in self._memory:
                self._memory.move_to_end(key)
                return self._memory[key]

        disk_img = self._load_from_disk(key)
        if disk_img is not None:
            with self._lock:
                self._put_memory(key, disk_img)
            return disk_img

        if queue_download:
            self._queue_tile_download(key, provider)
        return None

    def compose_viewport(
        self,
        provider_key: str,
        center_lat: float,
        center_lon: float,
        zoom: float,
        width: int,
        height: int,
    ) -> tuple[Image.Image, int, int]:
        """Stitch visible tiles around (center_lat, center_lon) into an RGB image."""
        w = max(1, int(width))
        h = max(1, int(height))
        provider = TILE_PROVIDERS.get(provider_key, TILE_PROVIDERS["none"])
        z = max(provider.min_zoom, min(provider.max_zoom, int(round(zoom))))

        canvas = Image.new("RGB", (w, h), (14, 18, 24))
        if provider.url_template is None:
            return canvas, 0, 0

        center_wx, center_wy = lat_lon_to_world_px(center_lat, center_lon, z)
        top_left_wx = center_wx - w * 0.5
        top_left_wy = center_wy - h * 0.5

        n = 1 << z
        min_tx = int(math.floor(top_left_wx / TILE_SIZE))
        max_tx = int(math.floor((top_left_wx + w - 1e-6) / TILE_SIZE))
        min_ty = max(0, int(math.floor(top_left_wy / TILE_SIZE)))
        max_ty = min(n - 1, int(math.floor((top_left_wy + h - 1e-6) / TILE_SIZE)))

        loaded = 0
        total = 0
        for ty in range(min_ty, max_ty + 1):
            for tx in range(min_tx, max_tx + 1):
                total += 1
                tile = self.get_tile(provider_key, z, tx, ty)
                px = int(round(tx * TILE_SIZE - top_left_wx))
                py = int(round(ty * TILE_SIZE - top_left_wy))
                if tile is not None:
                    canvas.paste(tile, (px, py))
                    loaded += 1
                else:
                    canvas.paste(self._fallback_tile, (px, py))
        return canvas, loaded, total

    def prefetch_region(
        self,
        provider_key: str,
        center_lat: float,
        center_lon: float,
        zoom_levels: list[int] | tuple[int, ...],
        radius_m: float,
    ) -> int:
        """Queue background downloads covering radius_m around center for offline caching."""
        provider = TILE_PROVIDERS.get(provider_key)
        if provider is None or provider.url_template is None:
            return 0
        radius_m = max(20.0, float(radius_m))
        dlat = math.degrees(radius_m / 6371000.0)
        cos_lat = max(0.05, math.cos(math.radians(clamp_lat(center_lat))))
        dlon = math.degrees(radius_m / (6371000.0 * cos_lat))

        queued = 0
        for raw_z in zoom_levels:
            z = max(provider.min_zoom, min(provider.max_zoom, int(raw_z)))
            tx_min, ty_min = lat_lon_to_tile_xy(center_lat + dlat, center_lon - dlon, z)
            tx_max, ty_max = lat_lon_to_tile_xy(center_lat - dlat, center_lon + dlon, z)
            for ty in range(min(ty_min, ty_max), max(ty_min, ty_max) + 1):
                for tx in range(min(tx_min, tx_max), max(tx_min, tx_max) + 1):
                    self.get_tile(provider_key, z, tx, ty, queue_download=True)
                    queued += 1
        return queued

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)
