import numpy as np
import pyvista as pv
from PIL import Image

# --- User settings ---
DEM_ASC = "output.asc"
PNG_PATH = "satellite_image.png"
PGW_PATH = "satellite_image.pgw"
CAM_HEIGHT = 65.0
ELEV_EXAGGERATION = 1.0
DOWNSAMPLE_FACTOR = 1

import rasterio

def read_asc(path, downsample=1):
    with rasterio.open(path) as src:
        z = src.read(1)
        transform = src.transform
        nodata = src.nodata
    if nodata is not None:
        z = np.where(z==nodata, np.nan, z)
    if downsample>1:
        z = z[::downsample, ::downsample]
        transform = transform * rasterio.Affine.scale(downsample, downsample)
    return z, transform

def build_grid(z, transform, exaggeration=1.0):
    nrows, ncols = z.shape
    x0, dx, _, y0, _, dy = transform.to_gdal()
    xs = x0 + np.arange(ncols)*dx
    ys = y0 + np.arange(nrows)*dy
    X, Y = np.meshgrid(xs, ys)
    Z = z*exaggeration
    return X, Y, Z

def read_png_pgw(png_path, pgw_path, target_shape):
    img = np.array(Image.open(png_path))
    with open(pgw_path) as f:
        lines = f.readlines()
        px_size_x = float(lines[0])
        rot_x     = float(lines[1])
        rot_y     = float(lines[2])
        px_size_y = float(lines[3])
        top_left_x = float(lines[4])
        top_left_y = float(lines[5])
    # Ridimensiona immagine per match DEM
    from skimage.transform import resize
    img_resized = resize(img, (target_shape[0], target_shape[1]), preserve_range=True, order=3).astype(np.uint8)
    return pv.numpy_to_texture(img_resized)

def compute_camera_position(X, Y, Z, direction="NW", height=40.0):
    min_x, max_x = np.nanmin(X), np.nanmax(X)
    min_y, max_y = np.nanmin(Y), np.nanmax(Y)
    cz = np.nanmean(Z)
    corners = {"NW": (min_x, max_y), "NE": (max_x, max_y),
               "SW": (min_x, min_y), "SE": (max_x, min_y)}
    cam_x, cam_y = corners[direction]
    cam_z = cz + height
    focal_corners = {"NW": corners["SE"], "NE": corners["SW"],
                     "SW": corners["NE"], "SE": corners["NW"]}
    focal_x, focal_y = focal_corners[direction]
    focal_z = cz
    return (cam_x, cam_y, cam_z), (focal_x, focal_y, focal_z)

# --- Main interattivo ---
def main():
    z, transform = read_asc(DEM_ASC, downsample=DOWNSAMPLE_FACTOR)
    X, Y, Z = build_grid(z, transform, exaggeration=ELEV_EXAGGERATION)

    grid = pv.StructuredGrid(X, Y, Z)
    grid["elevation"] = Z.ravel()
    grid.texture_map_to_plane(inplace=True)

    # --- Texture da PNG + PGW ---
    texture = read_png_pgw(PNG_PATH, PGW_PATH, Z.shape)

    # --- Plotter interattivo ---
    p = pv.Plotter()
    p.add_mesh(grid, texture=texture, smooth_shading=True)

    # Camera iniziale
    cam_pos, focal = compute_camera_position(X, Y, Z, direction="NW", height=CAM_HEIGHT)
    p.camera_position = [cam_pos, focal, (0,0,1)]

    # Aggiungi luci per migliorare visibilità
    p.add_light(pv.Light(position=cam_pos, focal_point=focal, color='white', intensity=0.9))

    # --- Aggiungi slider per altezze o zoom ---
    def update_height(value):
        cam = p.camera_position
        cam_pos_new = (cam[0][0], cam[0][1], np.nanmean(Z)+value)
        p.camera_position = [cam_pos_new, focal, (0,0,1)]
    p.add_slider_widget(update_height, [10, 200], title="Camera Height", value=CAM_HEIGHT)

    p.show()

if __name__ == "__main__":
    main()
