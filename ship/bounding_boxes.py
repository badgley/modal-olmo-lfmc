import itertools
import math

import geopandas as gpd
from pyproj import Transformer
from rslearn.utils import get_utm_ups_crs
from shapely.geometry import box

TILE_PX = 1024 # tile size in pixels
RES = 10 # pixel resolution in meters
K = 4 # number of tiles
D = TILE_PX * RES * K # stride (??)

from functools import lru_cache

def get_utm_bbox(z):
    """ Get utm bounding box across all lats
    """
    z_lons = [-180 + 6*(z-1), -180 + 6*z] # utm boxes cover all latitudes and 6 longitudes
    bbox = box(*[z_lons[0], -90, z_lons[1], 90])
    to_crs = 32600 + z 
    bbox = Transformer.from_crs(4326, to_crs, always_xy=True).transform_bounds(*bbox.bounds)
    return bbox

def get_tile_bounds(*,
    col:int,
    row:int,
    d:int
):
    """Tile utm zones in `d` wide squares"""
    return (col * d, row * d, (col+1) * d, (row+1) * d)

def get_boxes(
    tiles:list,
    crs:int,
    d:int
):
    """Return the bounds of `tiles`""" 
    return gpd.GeoDataFrame(geometry=[box(*get_tile_bounds(col=c, row=r, d=d)) for c, r in tiles], crs=crs)

@lru_cache
def get_us_bounds() -> gpd.GeoDataFrame:
    """Return CONUS boundaries. Used here for clipping"""
    return gpd.read_file('https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_nation_20m.zip')

def conus_clip(
    boxes:gpd.GeoDataFrame 
    ):
    
    us = get_us_bounds()
    us = us.to_crs(boxes.crs)
    gdf = gpd.sjoin(boxes, us, predicate='intersects')
    return gdf

def discretize_utm_zone(
        z:int,
        k:int=K
    ):
    d = TILE_PX * RES * k
    crs = 32600 + z # only works for conus (???) 
    utm_bbox = get_utm_bbox(z)
    # add tile pixels * pixel size in meters * number of tiles to get box size
    min_col, min_row, max_col, max_row = math.floor(utm_bbox[0] / d), math.floor(utm_bbox[1] / d), math.floor(utm_bbox[2] / d), math.floor(utm_bbox[3] / d)
    tiles = list(itertools.product(range(min_col, max_col+1), range(min_row, max_row+1)))
    boxes = get_boxes(tiles, crs, d)
    boxes = conus_clip(boxes)
    return boxes
