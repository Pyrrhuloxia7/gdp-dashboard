"""Run this program with the following command:
$ streamlit run greenspace_app.py
"""

import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from rasterio.io import MemoryFile
from rasterio.warp import transform as warp_transform

# Band order of the supplied five-band GeoTIFFs (1-indexed):
# 1 = NIR (nir08), 2 = Red, 3 = Green, 4 = Blue, 5 = Surface temperature (lwir11)
DEFAULT_BANDS = {"nir": 1, "red": 2, "green": 3, "blue": 4, "temp": 5}


# ----------------------------------------------------------------------------
# Metadata helpers
# ----------------------------------------------------------------------------
def parse_metadata_lines(text: str) -> dict:
    """Parse `key: value` or `key=value` lines. Splits on whichever separator appears first,
    so values that contain a colon (e.g., timestamps) are kept intact."""
    info = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        seps = [(line.index(s), s) for s in (":", "=") if s in line]
        if not seps:
            continue
        _, sep = min(seps)
        k, v = line.split(sep, 1)
        info[k.strip().lower()] = v.strip()
    return info


def parse_metadata_text(meta_path: Path) -> dict:
    """Parse an optional companion metadata text file on disk."""
    if meta_path and meta_path.exists() and meta_path.is_file():
        return parse_metadata_lines(meta_path.read_text(encoding="utf-8", errors="ignore"))
    return {}


def parse_metadata_text_from_bytes(raw_bytes: bytes) -> dict:
    """Parse uploaded metadata bytes."""
    return parse_metadata_lines(raw_bytes.decode("utf-8", errors="ignore"))


def _as_float(value, default: float) -> float:
    """Convert to float, falling back to the default if the value is missing or malformed."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@contextmanager
def open_raster(source):
    """Open a Path or a Streamlit UploadedFile. Uploads are read from their bytes every time,
    so repeated opens never depend on the stream's current position."""
    if hasattr(source, "getvalue"):
        with MemoryFile(source.getvalue()) as mem:
            with mem.open() as src:
                yield src
    else:
        with rasterio.open(source) as src:
            yield src


def extract_image_identity(source, filename: str, meta_dict: dict) -> dict:
    """Extract filename, location, acquisition date, and scaling metadata."""
    location = (
        meta_dict.get("location")
        or meta_dict.get("site")
        or meta_dict.get("place")
        or meta_dict.get("coordinates")
    )
    acq_date = (
        meta_dict.get("acquisition_date")
        or meta_dict.get("date")
        or meta_dict.get("acquired")
    )
    refl_scale = _as_float(meta_dict.get("refl_scale"), 2.75e-5)
    refl_offset = _as_float(meta_dict.get("refl_offset"), -0.2)
    temp_scale = _as_float(meta_dict.get("temp_scale"), 0.00341802)
    temp_offset = _as_float(meta_dict.get("temp_offset"), 149.0)

    try:
        with open_raster(source) as src:
            tags = src.tags()
            if not location:
                location = tags.get("LOCATION") or tags.get("SITE") or tags.get("PLACE")
            if not acq_date:
                acq_date = (
                    tags.get("ACQUISITION_DATE")
                    or tags.get("DATE")
                    or tags.get("DATETIME")
                )
            if "refl_scale" not in meta_dict and "REFL_SCALE" in tags:
                refl_scale = _as_float(tags["REFL_SCALE"], refl_scale)
            if "refl_offset" not in meta_dict and "REFL_OFFSET" in tags:
                refl_offset = _as_float(tags["REFL_OFFSET"], refl_offset)
            if "temp_scale" not in meta_dict and "TEMP_SCALE" in tags:
                temp_scale = _as_float(tags["TEMP_SCALE"], temp_scale)
            if "temp_offset" not in meta_dict and "TEMP_OFFSET" in tags:
                temp_offset = _as_float(tags["TEMP_OFFSET"], temp_offset)
            if not location and src.bounds is not None:
                cx = 0.5 * (src.bounds.left + src.bounds.right)
                cy = 0.5 * (src.bounds.top + src.bounds.bottom)
                # Landsat GeoTIFFs are usually in UTM (meters); convert to lat/lon for display.
                if src.crs is not None and not src.crs.is_geographic:
                    converted = warp_transform(src.crs, "EPSG:4326", [cx], [cy])
                    cx, cy = float(converted[0][0]), float(converted[1][0])
                location = f"Center (lat {cy:.4f}, lon {cx:.4f})"
    except Exception:
        pass

    return {
        "filename": filename,
        "location": location or "Not supplied",
        "acquisition_date": acq_date or "Not supplied",
        "refl_scale": refl_scale,
        "refl_offset": refl_offset,
        "temp_scale": temp_scale,
        "temp_offset": temp_offset,
    }


# ----------------------------------------------------------------------------
# Natural-color display
# ----------------------------------------------------------------------------
def stretch_rgb_2_98(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    """
    Build an RGB image with channels in (R, G, B) order.
    Per channel, stretch valid pixels from the 2nd percentile -> 0 to the 98th percentile -> 255,
    clip to [0, 255], convert to uint8, handle zero contrast safely, and render missing RGB pixels
    in bright magenta (255, 0, 255) so they stand out. Display only.
    """
    rgb_stack = np.stack([red, green, blue], axis=-1).astype(np.float64)
    missing_mask = ~np.all(np.isfinite(rgb_stack), axis=-1)
    out = np.zeros_like(rgb_stack, dtype=np.float64)

    for c in range(3):
        ch = rgb_stack[:, :, c]
        valid = ch[np.isfinite(ch) & (~missing_mask)]
        if valid.size == 0:
            out[:, :, c] = 0.0
            continue
        p2, p98 = np.percentile(valid, [2.0, 98.0])
        span = p98 - p2
        if math.isclose(float(span), 0.0) or span <= 0.0:
            out[:, :, c] = 128.0
        else:
            out[:, :, c] = np.clip((ch - p2) / span * 255.0, 0.0, 255.0)

    out = np.nan_to_num(out, nan=0.0, posinf=255.0, neginf=0.0)
    uint8_img = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    uint8_img[missing_mask] = (255, 0, 255)
    return uint8_img


# ----------------------------------------------------------------------------
# Per-image analysis
# ----------------------------------------------------------------------------
def analyze_raster(
    source,
    filename: str,
    meta_dict: dict,
    band_map: dict,
    ndvi_thresh: float,
    temp_thresh_f: float,
    grid_size: int,
):
    """Load a 5-band GeoTIFF once, convert bands once, compute metrics, NDVI, temp (F),
    and regional pairs."""
    identity = extract_image_identity(source, filename, meta_dict)

    try:
        with open_raster(source) as src:
            max_needed = max(band_map.values())
            if src.count < max_needed:
                return None, f"**{filename}**: Raster has {src.count} band(s), but band {max_needed} is required."
            raw_bands = {
                name: src.read(idx).astype(np.float64) for name, idx in band_map.items()
            }
            nodata = src.nodata
    except Exception as exc:
        return None, f"**{filename}**: Failed to open or read TIFF (`{exc}`)."

    # Mask missing data once per band. If the file declares no nodata value, use 0,
    # the documented Landsat Collection 2 fill value.
    fill = nodata if nodata is not None else 0
    for arr in raw_bands.values():
        arr[arr == fill] = np.nan
        arr[~np.isfinite(arr)] = np.nan

    # Apply reflectance & temperature conversions exactly once, using metadata.
    r_scale, r_off = identity["refl_scale"], identity["refl_offset"]
    t_scale, t_off = identity["temp_scale"], identity["temp_offset"]

    red_refl = raw_bands["red"] * r_scale + r_off
    green_refl = raw_bands["green"] * r_scale + r_off
    blue_refl = raw_bands["blue"] * r_scale + r_off
    nir_refl = raw_bands["nir"] * r_scale + r_off

    # Surface temperature: scaled DN -> Kelvin -> Celsius -> Fahrenheit
    temp_k = raw_bands["temp"] * t_scale + t_off
    temp_f = (temp_k - 273.15) * (9.0 / 5.0) + 32.0

    # Exclude missing or negative red/NIR from NDVI and paired regional means (NaN, never clipped).
    neg_rn_mask = (
        np.isnan(red_refl)
        | np.isnan(nir_refl)
        | (red_refl < 0.0)
        | (nir_refl < 0.0)
    )
    denom = red_refl + nir_refl
    ndvi = np.full(red_refl.shape, np.nan, dtype=np.float64)
    valid_ndvi_calc = (~neg_rn_mask) & (np.abs(denom) > 1e-12)
    ndvi[valid_ndvi_calc] = (
        nir_refl[valid_ndvi_calc] - red_refl[valid_ndvi_calc]
    ) / denom[valid_ndvi_calc]

    # Temperature validity (finite and physically plausible)
    valid_temp_mask = np.isfinite(temp_f) & (temp_f > -150.0)
    temp_clean = np.where(valid_temp_mask, temp_f, np.nan)

    valid_ndvi_vals = ndvi[np.isfinite(ndvi)]
    valid_temp_vals = temp_clean[np.isfinite(temp_clean)]
    if valid_ndvi_vals.size == 0 or valid_temp_vals.size == 0:
        return None, f"**{filename}**: Insufficient valid pixels after excluding missing/negative-reflectance values."

    total_pixels = red_refl.size
    mean_ndvi = float(np.mean(valid_ndvi_vals))
    veg_pct = float(np.mean(valid_ndvi_vals >= ndvi_thresh) * 100.0)
    ndvi_valid_pct = float(valid_ndvi_vals.size / total_pixels * 100.0)

    mean_temp_f = float(np.mean(valid_temp_vals))
    hot_pct = float(np.mean(valid_temp_vals > temp_thresh_f) * 100.0)
    temp_valid_pct = float(valid_temp_vals.size / total_pixels * 100.0)

    # Regional grid: paired regional means of NDVI and temperature
    h, w = int(ndvi.shape[0]), int(ndvi.shape[-1])
    r_edges = np.linspace(0, h, grid_size + 1, dtype=int)
    c_edges = np.linspace(0, w, grid_size + 1, dtype=int)
    reg_ndvi, reg_temp = [], []
    for r0, r1 in zip(r_edges[:-1], r_edges[1:]):
        for c0, c1 in zip(c_edges[:-1], c_edges[1:]):
            if r1 <= r0 or c1 <= c0:
                continue
            cell_ndvi = ndvi[r0:r1, c0:c1]
            cell_temp = temp_clean[r0:r1, c0:c1]
            paired_mask = np.isfinite(cell_ndvi) & np.isfinite(cell_temp)
            if np.any(paired_mask):
                reg_ndvi.append(float(np.mean(cell_ndvi[paired_mask])))
                reg_temp.append(float(np.mean(cell_temp[paired_mask])))

    reg_ndvi_arr = np.array(reg_ndvi, dtype=np.float64)
    reg_temp_arr = np.array(reg_temp, dtype=np.float64)
    if reg_ndvi_arr.size >= 2:
        sample_cov = float(np.cov(reg_ndvi_arr, reg_temp_arr, ddof=1)[0, 1])
    else:
        sample_cov = float("nan")

    rgb_uint8 = stretch_rgb_2_98(red_refl, green_refl, blue_refl)

    return {
        **identity,
        "rgb": rgb_uint8,
        "ndvi": ndvi,
        "temp_f": temp_clean,
        "mean_ndvi": mean_ndvi,
        "veg_pct": veg_pct,
        "ndvi_valid_count": int(valid_ndvi_vals.size),
        "ndvi_valid_pct": ndvi_valid_pct,
        "mean_temp_f": mean_temp_f,
        "hot_pct": hot_pct,
        "temp_valid_count": int(valid_temp_vals.size),
        "temp_valid_pct": temp_valid_pct,
        "total_pixels": int(total_pixels),
        "reg_ndvi": reg_ndvi_arr,
        "reg_temp": reg_temp_arr,
        "sample_cov": sample_cov,
    }, None


# ----------------------------------------------------------------------------
# Plot helper
# ----------------------------------------------------------------------------
def draw_map(plt, data, cmap, vmin, vmax, title, cbar_label, figsize):
    """Draw a map with axis labels and a colorbar on a shared color scale."""
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("Column (px)")
    ax.set_ylabel("Row (px)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(cbar_label)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ----------------------------------------------------------------------------
# Built-in Cape Horn case study (shown in the Wildfire NDVI Analysis tab)
# ----------------------------------------------------------------------------
CASE_STUDY_DIR = Path("data")  # folder that holds the five GeoTIFFs; change if needed

# Listed in chronological order. Location/date are used only if the file has no
# companion .txt metadata or GeoTIFF tags supplying them.
CASE_STUDY_FILES = [
    {"file": "cape_horn_before_2014_08.tif", "title": "Before (2014)",
     "location": "Cape Horn Fire, ID (Before)", "date": "2014-08-27"},
    {"file": "cape_horn_immediate_2015_08.tif", "title": "Immediate (2015)",
     "location": "Cape Horn Fire, ID (Immediate)", "date": "2015-08-05"},
    {"file": "cape_horn_1yr_2016_08.tif", "title": "1 year (2016)",
     "location": "Cape Horn Fire, ID (1 year)", "date": "2016-08-16"},
    {"file": "cape_horn_5yr_2020_08.tif", "title": "5 years (2020)",
     "location": "Cape Horn Fire, ID (5 years)", "date": "2020-08-02"},
    {"file": "cape_horn_10yr_2025_08.tif", "title": "10 years (2025)",
     "location": "Cape Horn Fire, ID (10 years)", "date": "2025-08-24"},
]


@st.cache_data(show_spinner="Analyzing Cape Horn case-study images...")
def load_case_study(dir_str, band_map, ndvi_thresh, temp_thresh_f, grid_size):
    """Analyze the five built-in GeoTIFFs (cached so reruns stay fast)."""
    results, errors = [], []
    for spec in CASE_STUDY_FILES:
        path = Path(dir_str) / spec["file"]
        if not path.exists():
            errors.append(f"**{spec['file']}**: file not found in `{dir_str}`.")
            continue
        meta = parse_metadata_text(path.with_suffix(".txt"))
        meta.setdefault("location", spec["location"])
        meta.setdefault("acquisition_date", spec["date"])
        res, err = analyze_raster(
            source=path,
            filename=spec["file"],
            meta_dict=meta,
            band_map=band_map,
            ndvi_thresh=ndvi_thresh,
            temp_thresh_f=temp_thresh_f,
            grid_size=grid_size,
        )
        if err:
            errors.append(err)
        if res is not None:
            res["title"] = spec["title"]
            results.append(res)
    return results, errors


def render_case_study(plt, band_map, ndvi_thresh, temp_thresh_f, grid_size):
    """Comparison plot, side-by-side maps, and per-image NDVI vs. temperature scatters."""
    st.subheader("Cape Horn Fire: Results")
    results, errors = load_case_study(
        str(CASE_STUDY_DIR), band_map, float(ndvi_thresh), float(temp_thresh_f), int(grid_size)
    )
    for msg in errors:
        st.error(msg)
    if not results:
        st.info(f"Place the case-study GeoTIFFs in `{CASE_STUDY_DIR}` to display results here.")
        return

    # Shared color scales across all images
    ndvi_vmin = min(float(np.nanmin(r["ndvi"])) for r in results)
    ndvi_vmax = max(float(np.nanmax(r["ndvi"])) for r in results)
    if math.isclose(ndvi_vmin, ndvi_vmax):
        ndvi_vmin, ndvi_vmax = -1.0, 1.0
    temp_vmin = min(float(np.nanmin(r["temp_f"])) for r in results)
    temp_vmax = max(float(np.nanmax(r["temp_f"])) for r in results)
    if math.isclose(temp_vmin, temp_vmax):
        temp_vmin, temp_vmax = temp_vmin - 1.0, temp_vmax + 1.0

    # --- Comparison plot ---
    st.markdown("### Comparison Plot: Vegetation & Surface Temperature")
    labels = [f"{r['filename']}\n({r['acquisition_date']})" for r in results]
    x_idx = np.arange(len(results))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.bar(x_idx, [r["veg_pct"] for r in results], color="#2e7d32")
    ax1.set_title(f"Vegetation Cover (NDVI >= {ndvi_thresh:.2f})")
    ax1.set_ylabel("Vegetation Area (%)")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    ax1.set_ylim(0, max(100.0, max(r["veg_pct"] for r in results) * 1.15))
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2.bar(x_idx, [r["mean_temp_f"] for r in results], color="#d84315")
    ax2.set_title("Mean Surface Temperature (°F)")
    ax2.set_ylabel("Temperature (°F)")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # --- Side-by-side maps ---
    st.markdown("### Side-by-Side Maps (Shared NDVI & Temperature Scales)")
    for r in results:
        st.markdown(f"**{r['filename']}** — *Location:* {r['location']} | *Date:* {r['acquisition_date']}")
        c_rgb, c_ndvi, c_temp = st.columns(3)
        with c_rgb:
            st.image(
                r["rgb"],
                caption="Natural Color (R, G, B; 2–98% stretch; magenta = missing)",
                use_container_width=True,
            )
        with c_ndvi:
            draw_map(plt, r["ndvi"], "RdYlGn", ndvi_vmin, ndvi_vmax, "NDVI (Shared Scale)", "NDVI", (4.2, 3.6))
        with c_temp:
            draw_map(plt, r["temp_f"], "inferno", temp_vmin, temp_vmax, "Surface Temp °F (Shared Scale)", "Temp (°F)", (4.2, 3.6))

    # --- Individual regional mean NDVI vs. surface temperature ---
    st.markdown("### Regional Mean NDVI vs. Surface Temperature (Each Image)")
    st.caption(f"Each point is one cell of the {grid_size}x{grid_size} grid. Axes are shared across images.")
    all_x = np.concatenate([r["reg_ndvi"] for r in results if len(r["reg_ndvi"])] or [np.array([0.0, 1.0])])
    all_y = np.concatenate([r["reg_temp"] for r in results if len(r["reg_temp"])] or [np.array([0.0, 1.0])])
    xpad = 0.05 * max(float(all_x.max() - all_x.min()), 1e-6)
    ypad = 0.05 * max(float(all_y.max() - all_y.min()), 1e-6)
    xlim = (float(all_x.min()) - xpad, float(all_x.max()) + xpad)
    ylim = (float(all_y.min()) - ypad, float(all_y.max()) + ypad)

    for i in range(0, len(results), 3):
        cols = st.columns(3)
        for col, r in zip(cols, results[i:i + 3]):
            with col:
                fig_s, ax_s = plt.subplots(figsize=(4.4, 3.8))
                if len(r["reg_ndvi"]) >= 2:
                    ax_s.scatter(r["reg_ndvi"], r["reg_temp"], alpha=0.8, edgecolors="k", linewidths=0.5)
                    ax_s.set_xlim(*xlim)
                    ax_s.set_ylim(*ylim)
                    ax_s.grid(True, linestyle="--", alpha=0.4)
                else:
                    ax_s.text(0.5, 0.5, "Insufficient paired regions", ha="center", va="center")
                ax_s.set_title(f"{r['title']} ({r['acquisition_date']})", fontsize=10)
                ax_s.set_xlabel("Regional Mean NDVI")
                ax_s.set_ylabel("Regional Mean Surface Temp (°F)")
                plt.tight_layout()
                st.pyplot(fig_s)
                plt.close(fig_s)
                cov = r["sample_cov"]
                st.caption(f"Regional Cov(NDVI, °F): {cov:.4f}" if math.isfinite(cov) else "Regional Cov: N/A")
# ============================================================================
# PASTE YOUR BACKGROUND INFORMATION TEXT BELOW
# Supports standard Markdown (headings, bullet points, bold text, links, etc.).
# ============================================================================
BACKGROUND_INFO_MARKDOWN = """
## Examining NDVI change after wildfire

How long does it take for vegetation to recover after a wildfire?

One way to approach this question is to examine the Normalized Difference Vegetation Index (NDVI) of satellite imagery from a wildfire site. NDVI is a function of the reflectance of visible red light and near-infrared light, and is used to measure the health and density of foliage. Although NDVI data do not provide a complete picture of biodiversity or other measures of ecosystem health, comparing NDVI measurements from before, immediately following, and many years after a wildfire is an easy and inexpensive way to evaluate the revegetation of an area.

Unfortunately, the criteria that make a fire ideal for this sort of analysis are relatively precise. The satellite data bands we inspected for this project have only been widely available since 2013, meaning that the decade-long comparison we wanted (plus a “before” photo from the previous year) would only be possible with wildfires between 2014 and 2016. Additionally, we could only consider sites that had experienced no fires since the wildfire in question to avoid areas where long-term revegetation was disrupted. Finally, all wildfires we chose were contained before the end of the summer, so that we could collect a data point from immediately after the fire during the summer months when NDVI is highest, rather than waiting a winter and spring during which new vegetation could grow and decrease the impact of the fire on our data.

After a considerable amount of searching, we found 3 2015 wildfires which fit all these constraints. The Cape Horn Fire began in northern Idaho on July 5th, 2015 from unknown causes, and was contained in less than two weeks thanks to both official firefighters and 13 homeowners who stayed behind despite evacuation orders and protected all but six houses from the fire. The Sheep Draw Fire also started due to unknown causes and burned throughout March 2015 in northwestern South Dakota. This fire caused concern over its proximity to natural gas wells and associated structures before its containment in early April. It is also the largest fire on this list, burning nearly 14,000 acres of land. The Sockeye Fire was first reported on June 14th, 2015 in Willow, Alaska (near Anchorage), and its cause is highly disputed. A resident couple was suspected of starting the fire with a poorly managed burn pit but was acquitted by jury after a heated trial. 55 homes were destroyed and several sled dogs were killed in the fire before it was contained on July 10th.



"""
# ============================================================================
# END OF BACKGROUND INFORMATION TEXT
# ============================================================================


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
def main():
    import matplotlib.pyplot as plt

    st.set_page_config(page_title="Green Space Comparison App", layout="wide")
    st.title(":green[Green Space: Satellite Vegetation & Surface Temperature Comparison]")
    st.caption(
        "Compare two or more five-band Landsat Collection 2 Level-2 GeoTIFF images across "
        "whole-image metrics and intra-image regional relationships."
    )

    # Sidebar controls
    st.sidebar.header("1. Select or Upload GeoTIFFs (2+)")
    source_mode = st.sidebar.radio("Input source:", ["Upload Files", "Local Directory / Paths"])

    selected_items = []
    if source_mode == "Upload Files":
        uploaded_tifs = st.sidebar.file_uploader(
            "Select two or more .tif / .tiff files",
            type=["tif", "tiff"],
            accept_multiple_files=True,
        )
        uploaded_txts = st.sidebar.file_uploader(
            "Optional companion metadata .txt files (matched by stem)",
            type=["txt"],
            accept_multiple_files=True,
        )
        txt_lookup = {
            Path(f.name).stem: parse_metadata_text_from_bytes(f.getvalue())
            for f in (uploaded_txts or [])
        }
        for uf in uploaded_tifs or []:
            selected_items.append(
                {
                    "name": uf.name,
                    "source": uf,
                    "meta_dict": txt_lookup.get(Path(uf.name).stem, {}),
                }
            )
    else:
        folder_str = st.sidebar.text_input("Folder path containing .tif files:", value="data")
        folder_path = Path(folder_str)
        if folder_path.exists() and folder_path.is_dir():
            tif_files = sorted(
                list(folder_path.glob("*.tif")) + list(folder_path.glob("*.tiff"))
            )
            chosen_names = st.sidebar.multiselect(
                "Choose two or more GeoTIFFs:",
                options=[p.name for p in tif_files],
                default=[p.name for p in tif_files[:2]],
            )
            for name in chosen_names:
                p = folder_path / name
                selected_items.append(
                    {
                        "name": p.name,
                        "source": p,
                        "meta_dict": parse_metadata_text(p.with_suffix(".txt")),
                    }
                )
        else:
            st.sidebar.info(
                f"Directory `{folder_str}` not found yet. Upload files or enter a valid folder path."
            )

    st.sidebar.header("2. Band Mapping (5-Band Format)")
    b_nir = st.sidebar.number_input("NIR Band (nir08)", min_value=1, max_value=10, value=DEFAULT_BANDS["nir"], step=1)
    b_red = st.sidebar.number_input("Red Band (red)", min_value=1, max_value=10, value=DEFAULT_BANDS["red"], step=1)
    b_green = st.sidebar.number_input("Green Band (green)", min_value=1, max_value=10, value=DEFAULT_BANDS["green"], step=1)
    b_blue = st.sidebar.number_input("Blue Band (blue)", min_value=1, max_value=10, value=DEFAULT_BANDS["blue"], step=1)
    b_temp = st.sidebar.number_input("Surface Temp Band (lwir11)", min_value=1, max_value=10, value=DEFAULT_BANDS["temp"], step=1)

    st.sidebar.header("3. Thresholds & Regional Grid")
    ndvi_thresh = st.sidebar.slider("Vegetation NDVI Threshold (>=)", min_value=-0.2, max_value=0.9, value=0.20, step=0.05)
    temp_thresh_f = st.sidebar.number_input("High Surface Temp Threshold (> °F)", value=120.0, step=5.0)
    grid_size = st.sidebar.slider("Regional Grid Size (N x N)", min_value=2, max_value=20, value=10, step=1)

    band_map = {
        "red": int(b_red),
        "green": int(b_green),
        "blue": int(b_blue),
        "nir": int(b_nir),
        "temp": int(b_temp),
    }
    if len(set(band_map.values())) < len(band_map):
        st.error("Each of red, green, blue, NIR, and temperature must use a different band number.")
        return

    tab_bg, tab_comp, tab_detail = st.tabs(
        ["Wildfire NDVI Analysis", "Comparison View", "Individual Image Analysis"]
    )

    with tab_bg:
        st.markdown(BACKGROUND_INFO_MARKDOWN)
        st.divider()

        render_case_study(plt, band_map, ndvi_thresh, temp_thresh_f, grid_size)
        st.divider()

        # Smaller References Section
        st.subheader("References")
        # ... keep all your existing st.caption(...) reference lines unchanged ...

# Smaller References Section
        st.subheader("References")
        st.caption("1. Butteri, P. (2015). Incident summary: Sockeye fire. https://fire.ak.blm.gov/content/aicc/team_left/03.%20Alaska%20CIMT%20Incident%20Archive/Alaska%20IMT%20Incident%20Summaries/2014-2018%20Summaries/2015%20Sockeye%20Summary.pdf")
        st.caption("2. Caldwell, S. (2017, May 14). Jury finds Anchorage couple not guilty in Sockeye fire case. Anchorage Daily News. https://www.adn.com/alaska-news/2017/05/12/court-rules-anchorage-couple-not-guilty-in-2015-sockeye-fire-case/")
        st.caption("3. FireFootprint. (n.d.). United States historical wildfire perimeters. FireFootprint. Retrieved November 28, 2026, from https://firefootprint.com/")
        st.caption("4. Liberto, T. (2015, July 24). Wildfires burn up Western North America | NOAA climate.Gov. Www.Climate.Gov. https://www.climate.gov/news-features/event-tracker/wildfires-burn-western-north-america")
        st.caption("5. SDPB, Ray, C. M., & Published March 31, 2015 at 11:23 AM CDT. (2015, March 31). Sheep draw fire threatens gas Wells. SDPB South Dakota Public Broadcasting. SDPB. https://www.sdpb.org/news/2015-03-31/sheep-draw-fire-threatens-gas-wells")
        st.caption("6. Sockeye fire. (2026). In Wikipedia. https://en.wikipedia.org/w/index.php?title=Sockeye_Fire&oldid=1361964477")
        st.caption("7. Vogel, R. B. (2016, January). Remembering the 2015 cape horn fire – cape horn estates – a gated community in Bayview, Idaho. Capehornestates.Com. https://capehornestates.com/remembering-the-2015-cape-horn-fire/")
    results = []
    error_messages = []
    ready_for_comparison = False

    if len(selected_items) < 2:
        error_messages.append("Please select or upload **at least two** GeoTIFF images to run a comparison.")
    else:
        for item in selected_items:
            res, err = analyze_raster(
                source=item["source"],
                filename=item["name"],
                meta_dict=item["meta_dict"],
                band_map=band_map,
                ndvi_thresh=float(ndvi_thresh),
                temp_thresh_f=float(temp_thresh_f),
                grid_size=int(grid_size),
            )
            if err:
                error_messages.append(err)
            if res is not None:
                results.append(res)

        if len(results) < 2:
            error_messages.append(
                "At least **two** valid images with sufficient valid data are required for side-by-side comparison."
            )
        else:
            ready_for_comparison = True

    with tab_comp:
        st.markdown(
            f"**Analysis Rules:** Pixels with negative Red or NIR reflectance (`< 0`) or missing values "
            f"are set to `NaN` (never clipped) and excluded from NDVI and paired regional means. "
            f"Vegetation is defined as **NDVI >= {ndvi_thresh:.2f}**, high surface temperature as "
            f"**> {temp_thresh_f:.1f} °F**, and regional summaries use a **{grid_size}x{grid_size}** grid per image."
        )
        for msg in error_messages:
            if "at least two" in msg or "At least **two**" in msg:
                st.warning(msg)
            else:
                st.error(msg)

        if ready_for_comparison:
            ndvi_vmin = min(float(np.nanmin(r["ndvi"])) for r in results)
            ndvi_vmax = max(float(np.nanmax(r["ndvi"])) for r in results)
            if math.isclose(ndvi_vmin, ndvi_vmax):
                ndvi_vmin, ndvi_vmax = -1.0, 1.0

            temp_vmin = min(float(np.nanmin(r["temp_f"])) for r in results)
            temp_vmax = max(float(np.nanmax(r["temp_f"])) for r in results)
            if math.isclose(temp_vmin, temp_vmax):
                temp_vmin, temp_vmax = temp_vmin - 1.0, temp_vmax + 1.0

            st.subheader("Selected Image Metadata")
            id_df = pd.DataFrame(
                [
                    {
                        "Label": f"Image {i + 1}",
                        "Filename": r["filename"],
                        "Location": r["location"],
                        "Acquisition Date": r["acquisition_date"],
                    }
                    for i, r in enumerate(results)
                ]
            )
            st.dataframe(id_df, use_container_width=True, hide_index=True)

            st.markdown("### Whole-Image Summary Comparison")
            comp_df = pd.DataFrame(
                [
                    {
                        "Image": f"{r['filename']} ({r['acquisition_date']})",
                        "Location": r["location"],
                        "Mean NDVI": round(r["mean_ndvi"], 4),
                        f"Veg % (>= {ndvi_thresh:.2f})": round(r["veg_pct"], 2),
                        "Valid NDVI Pixels": f"{r['ndvi_valid_count']:,} ({r['ndvi_valid_pct']:.1f}%)",
                        "Mean Temp (°F)": round(r["mean_temp_f"], 2),
                        f"Temp > {temp_thresh_f:.0f}°F (%)": round(r["hot_pct"], 2),
                        "Valid Temp Pixels": f"{r['temp_valid_count']:,} ({r['temp_valid_pct']:.1f}%)",
                        "Regional Cov(NDVI, °F)": round(r["sample_cov"], 4) if math.isfinite(r["sample_cov"]) else "N/A",
                    }
                    for r in results
                ]
            )
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            st.markdown("### Comparison Plot: Vegetation & Surface Temperature")
            labels = [f"{r['filename']}\n({r['acquisition_date']})" for r in results]
            x_idx = np.arange(len(results))
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

            ax1.bar(x_idx, [r["veg_pct"] for r in results], color="#2e7d32")
            ax1.set_title(f"Vegetation Cover (NDVI >= {ndvi_thresh:.2f})")
            ax1.set_ylabel("Vegetation Area (%)")
            ax1.set_xticks(x_idx)
            ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
            ax1.set_ylim(0, max(100.0, max(r["veg_pct"] for r in results) * 1.15))
            ax1.grid(axis="y", linestyle="--", alpha=0.4)

            ax2.bar(x_idx, [r["mean_temp_f"] for r in results], color="#d84315")
            ax2.set_title("Mean Surface Temperature (°F)")
            ax2.set_ylabel("Temperature (°F)")
            ax2.set_xticks(x_idx)
            ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
            ax2.grid(axis="y", linestyle="--", alpha=0.4)

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.markdown("### Side-by-Side Maps (Shared NDVI & Temperature Scales)")
            for r in results:
                st.markdown(
                    f"**{r['filename']}** — *Location:* {r['location']} | *Date:* {r['acquisition_date']}"
                )
                c_rgb, c_ndvi, c_temp = st.columns(3)
                with c_rgb:
                    st.image(
                        r["rgb"],
                        caption="Natural Color (R, G, B; 2–98% stretch; magenta = missing)",
                        use_container_width=True,
                    )
                with c_ndvi:
                    draw_map(plt, r["ndvi"], "RdYlGn", ndvi_vmin, ndvi_vmax, "NDVI (Shared Scale)", "NDVI", (4.2, 3.6))
                with c_temp:
                    draw_map(plt, r["temp_f"], "inferno", temp_vmin, temp_vmax, "Surface Temp °F (Shared Scale)", "Temp (°F)", (4.2, 3.6))

    with tab_detail:
        if not ready_for_comparison:
            st.info("Select or upload at least two valid GeoTIFF images to inspect individual images.")
        else:
            ndvi_vmin = min(float(np.nanmin(r["ndvi"])) for r in results)
            ndvi_vmax = max(float(np.nanmax(r["ndvi"])) for r in results)
            if math.isclose(ndvi_vmin, ndvi_vmax):
                ndvi_vmin, ndvi_vmax = -1.0, 1.0

            temp_vmin = min(float(np.nanmin(r["temp_f"])) for r in results)
            temp_vmax = max(float(np.nanmax(r["temp_f"])) for r in results)
            if math.isclose(temp_vmin, temp_vmax):
                temp_vmin, temp_vmax = temp_vmin - 1.0, temp_vmax + 1.0

            choice_labels = [
                f"{i + 1}: {r['filename']} ({r['acquisition_date']})" for i, r in enumerate(results)
            ]
            selected_idx = st.selectbox(
                "Select an image for detailed & regional inspection:",
                range(len(results)),
                format_func=lambda i: choice_labels[i],
            )
            r = results[selected_idx]

            st.markdown(f"### {r['filename']}")
            st.write(f"**Location:** {r['location']} | **Acquisition Date:** {r['acquisition_date']}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Mean NDVI", f"{r['mean_ndvi']:.4f}", f"{r['ndvi_valid_pct']:.1f}% valid")
            m2.metric(f"Veg % (>= {ndvi_thresh:.2f})", f"{r['veg_pct']:.2f}%")
            m3.metric("Mean Temp (°F)", f"{r['mean_temp_f']:.2f} °F", f"{r['temp_valid_pct']:.1f}% valid")
            m4.metric(f"Temp > {temp_thresh_f:.0f}°F", f"{r['hot_pct']:.2f}%")

            st.write(
                f"**Regional Paired Sample Covariance ({grid_size}x{grid_size} grid):** "
                f"`{r['sample_cov']:.4f}` across `{len(r['reg_ndvi'])}` valid regions."
            )

            col_left, col_right = st.columns(2)
            with col_left:
                st.image(
                    r["rgb"],
                    caption="Natural Color (R, G, B; 2–98% stretch; magenta = missing)",
                    use_container_width=True,
                )
            with col_right:
                fig_s, ax_s = plt.subplots(figsize=(5.2, 4.2))
                if len(r["reg_ndvi"]) >= 2:
                    ax_s.scatter(r["reg_ndvi"], r["reg_temp"], alpha=0.8, edgecolors="k", linewidths=0.5)
                    ax_s.set_title(f"Regional Mean NDVI vs. Surface Temp ({r['filename']})", fontsize=10)
                    ax_s.grid(True, linestyle="--", alpha=0.4)
                else:
                    ax_s.text(0.5, 0.5, "Insufficient paired regions for scatter plot", ha="center", va="center")
                ax_s.set_xlabel("Regional Mean NDVI")
                ax_s.set_ylabel("Regional Mean Surface Temp (°F)")
                plt.tight_layout()
                st.pyplot(fig_s)
                plt.close(fig_s)

            col_n, col_t = st.columns(2)
            with col_n:
                draw_map(plt, r["ndvi"], "RdYlGn", ndvi_vmin, ndvi_vmax, "NDVI (Shared Scale)", "NDVI", (5.2, 4.2))
            with col_t:
                draw_map(plt, r["temp_f"], "inferno", temp_vmin, temp_vmax, "Surface Temp °F (Shared Scale)", "Temp (°F)", (5.2, 4.2))


if __name__ == "__main__":
    main()

# Code written with the assistance of Claude AI