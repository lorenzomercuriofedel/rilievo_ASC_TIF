"""
terrain_view_pyvista.py
Read an ESRI ASCII grid (.asc), build a 3D surface and render a view
from 65 m height located to the NW, looking SE.
Outputs: PNG image "terrain_view_pyvista_<timestamp>.png".
"""

import numpy as np
import rasterio
import pyvista as pv
import math
import datetime
from rasterio.enums import Resampling
from pyproj import Transformer
import contextily as ctx

# --- User settings ---
INPUT_ASC = "output.asc"      # path to your ASC file
CAMERA_HEIGHT_M = 65.0
VIEW_DIRECTION = "NW"         # "NW", "NE", "SW", "SE"
DOWNSAMPLE_FACTOR = 1
ELEV_EXAGGERATION = 1.0
DEM_CRS = "EPSG:32632"        # CRS del DEM

ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
OUTPUT_PNG = f"terrain_view_pyvista_{ts}.png"

# --- Functions ---

def read_asc(path, downsample=1):
    with rasterio.open(path) as src:
        full = src.read(1)
        transform = src.transform
        nodata = src.nodata
    if nodata is not None:
        full = np.where(full == nodata, np.nan, full)
    if downsample > 1:
        full = full[::downsample, ::downsample]
        transform = transform * rasterio.Affine.scale(downsample, downsample)
    return full, transform

def build_grid(z, transform, exaggeration=1.0):
    nrows, ncols = z.shape
    x0, dx, _, y0, _, dy = transform.to_gdal()
    xs = x0 + np.arange(ncols) * dx
    ys = y0 + np.arange(nrows) * dy
    X, Y = np.meshgrid(xs, ys)
    Z = np.array(z) * exaggeration
    return X, Y, Z

def compute_camera_position(X, Y, Z, direction="NW", height=40.0, distance_factor=1.0):
    Z_flip = np.flipud(Z)
    min_x, max_x = np.nanmin(X), np.nanmax(X)
    min_y, max_y = np.nanmin(Y), np.nanmax(Y)
    cz = np.nanmean(Z_flip)

    corners = {"NW": (min_x, max_y), "NE": (max_x, max_y),
               "SW": (min_x, min_y), "SE": (max_x, min_y)}
    cam_x, cam_y = corners[direction]
    cam_z = cz + height

    focal_corners = {"NW": corners["SE"], "NE": corners["SW"],
                     "SW": corners["NE"], "SE": corners["NW"]}
    focal_x, focal_y = focal_corners[direction]
    focal_z = cz
    return (cam_x, cam_y, cam_z), (focal_x, focal_y, focal_z)

# --- Main ---

def main():
    print("Reading DEM...")
    z, transform = read_asc(INPUT_ASC, downsample=DOWNSAMPLE_FACTOR)
    print("Building grid...")
    X, Y, Z = build_grid(z, transform, exaggeration=ELEV_EXAGGERATION)

    # --- StructuredGrid ---
    grid = pv.StructuredGrid(X, Y, Z)
    grid["elevation"] = Z.ravel()
    grid.texture_map_to_plane(inplace=True)  # genera texture coordinates

    # --- Bounding box CRS -> WebMercator ---
    min_x, max_x = np.nanmin(X), np.nanmax(X)
    min_y, max_y = np.nanmin(Y), np.nanmax(Y)
    transformer = Transformer.from_crs(DEM_CRS, "EPSG:3857", always_xy=True)
    min_x_3857, min_y_3857 = transformer.transform(min_x, min_y)
    max_x_3857, max_y_3857 = transformer.transform(max_x, max_y)

    # --- Download satellite imagery ---
    print("Downloading satellite imagery (ESRI World Imagery)...")
    # --- Read satellite PNG + PGW ---
    from PIL import Image

    png_path = "satellite_image.png"
    pgw_path = "satellite_image.pgw"

    # Leggi PNG
    img = np.array(Image.open(png_path))

    # Leggi PGW
    with open(pgw_path) as f:
        lines = f.readlines()
        px_size_x = float(lines[0])
        rot_x     = float(lines[1])
        rot_y     = float(lines[2])
        px_size_y = float(lines[3])
        top_left_x = float(lines[4])
        top_left_y = float(lines[5])

    # Normalizza immagine
    if img.dtype != np.uint8:
        img = (img / np.max(img) * 255).astype(np.uint8)

    # Converti in texture PyVista
    texture = pv.numpy_to_texture(img)
    # --- Plot ---
    p = pv.Plotter(off_screen=True, window_size=(1600, 1200))
    p.add_mesh(grid, texture=texture, smooth_shading=True)

    # --- COMMENTATO: scalars = evitano sfumature blu sulla texture ---
    # p.add_mesh(grid, scalars="elevation", show_scalar_bar=True, smooth_shading=True)

    cam_pos, focal = compute_camera_position(X, Y, Z, direction=VIEW_DIRECTION,
                                             height=CAMERA_HEIGHT_M)
    p.camera_position = [cam_pos, focal, (0,0,1)]
    p.add_light(pv.Light(position=cam_pos, focal_point=focal, color='white', intensity=0.9))
    p.set_background("white")

    print("Rendering...")
    p.show(screenshot=OUTPUT_PNG)
    print(f"Saved image to {OUTPUT_PNG}")

if __name__ == "__main__":
    main()
