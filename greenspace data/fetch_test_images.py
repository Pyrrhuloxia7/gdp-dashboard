"""
Download test scenes from Microsoft Planetary Computer (Landsat Collection 2 Level-2)
and save them as five-band GeoTIFFs in the band order the Green Space app expects:

    1 = nir08, 2 = red, 3 = green, 4 = blue, 5 = lwir11 (surface temperature)

Raw digital numbers are written unchanged (uint16, nodata = 0), so the app applies
the reflectance/temperature conversions exactly once. A companion .txt file with the
location and acquisition date is written next to each TIFF.

"""
from pathlib import Path
from typing import Any

import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

BAND_ASSETS = ["nir08", "red", "green", "blue", "lwir11"]  # must match the app's band order
SITES = [
    # (file stem, label, latitude, longitude)
    ("phoenix", "Phoenix, AZ", 33.4484, -112.0740),
    ("portland", "Portland, OR", 45.5152, -122.6784),
]
DATE_RANGE = "2025-06-15/2025-07-15"
HALF_DEG = 0.1  # bounding box extends 0.1 degrees in each direction
MAX_CLOUD = 20  # percent, whole-scene cloud cover
OUT_DIR = Path("data")


def fetch_site(catalog, stem, label, lat, lon):
    bbox = [lon - HALF_DEG, lat - HALF_DEG, lon + HALF_DEG, lat + HALF_DEG]
    search = catalog.search(
        collections=["landsat-c2-l2"],
        bbox=bbox,
        datetime=DATE_RANGE,
        query={
            "eo:cloud_cover": {"lt": MAX_CLOUD},
            "platform": {"in": ["landsat-8", "landsat-9"]},
        },
    )
    items = list(search.item_collection())

    # Keep only scenes whose footprint envelope contains the whole box.
    items = [
        it for it in items
        if it.bbox[0] <= bbox[0] and it.bbox[1] <= bbox[1]
        and it.bbox[2] >= bbox[2] and it.bbox[3] >= bbox[3]
    ]
    if not items:
        raise RuntimeError(f"No suitable scene for {label}. Try a wider date range or higher MAX_CLOUD.")

    item = min(items, key=lambda i: i.properties.get("eo:cloud_cover", 100.0))

    arrays = []
    window = None
    profile: Any = None  # GTiff creation options; Any avoids false type-checker errors on **profile
    for key in BAND_ASSETS:
        with rasterio.open(item.assets[key].href) as src:
            if window is None:
                utm_bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
                window = from_bounds(*utm_bounds, transform=src.transform).round_offsets().round_lengths()
                profile = dict(
                    driver="GTiff", count=len(BAND_ASSETS), dtype="uint16",
                    crs=src.crs, transform=src.window_transform(window),
                    width=int(window.width), height=int(window.height),
                    nodata=0, compress="deflate",
                )
            arrays.append(src.read(1, window=window))

    if profile is None:
        raise RuntimeError(f"No band data was read for {label}.")

    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise RuntimeError(f"Bands for {label} have different shapes: {shapes}")

    OUT_DIR.mkdir(exist_ok=True)
    tif_path = OUT_DIR / f"{stem}.tif"
    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(np.stack(arrays).astype("uint16"))

    acquired = item.datetime.date().isoformat() if item.datetime else str(item.properties.get("datetime"))
    meta = (
        f"location: {label} ({lat}, {lon})\n"
        f"acquisition_date: {acquired}\n"
        f"scene_id: {item.id}\n"
        f"cloud_cover: {item.properties.get('eo:cloud_cover')}\n"
    )
    (OUT_DIR / f"{stem}.txt").write_text(meta, encoding="utf-8")
    print(f"{label}: wrote {tif_path} ({profile['height']}x{profile['width']} px) from {item.id}")


def main():
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    for stem, label, lat, lon in SITES:
        try:
            fetch_site(catalog, stem, label, lat, lon)
        except Exception as exc:
            print(f"{label}: FAILED ({exc})")


if __name__ == "__main__":
    main()