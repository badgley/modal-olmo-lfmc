#| hide 
import json
from pathlib import Path

from fastai.vision.all import * 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from sklearn.metrics import mean_squared_error
from torchvision.transforms.functional import center_crop

#| hide
ROOT = '/app/data/lfmc-data/lfmc'
S2_ORDER = ['B02_B03_B04_B08', 'B05_B06_B07_B8A_B11_B12', 'B01_B09'] # order olmoearth expects to get s2 data

def load_label_data(path):
    with rasterio.open(f"{path}/layers/labels/value/geotiff.tif") as r:
        y = r.read(1)
    return y

def get_label(arr:np.ndarray) -> float:
    """Return lfmc value from buffered arr (its the only non-negative value!)"""
    mask = arr!= -1
    vals = arr[mask]
    if len(vals) != 1:
        raise ValueError("Should only be one LFMC value")
    
    return float(vals[0])

def get_split(path):
    """Get sample split -- train, test, validation"""
    j = json.load(open(path / 'metadata.json'))
    return j['options']['split']

def load_tif(path, size=63):
    with rasterio.open(path) as r:
        arr = r.read(out_shape=(r.count, size, size)).astype('float32') # r.count gives number of bands
    return arr

def get_s1(path):
    tif_paths = get_sensor_tifs(path, 'sentinel1')
    return [load_tif(path) for path in tif_paths]

def get_s2(path):
    """Concatenate together all sentinel2 bands from a single date
    
    they get this structure from `rslearn`
    """
    tif_paths = get_sensor_tifs(path, 'sentinel2')
    store = []
    for i in range(0, len(tif_paths), 3):
        group = tif_paths[i:i+3]
        store.append(np.concatenate([load_tif(tp) for tp in group]))
    return store

def timestamp(p):
    """extract month code from filename for sorting"""
    try:
        return f"{int(p.parts[-3].split('.')[1]):02d}"
    except IndexError:
        return '00'

def get_sensor_tifs(path, sensor):
    """Load sentinel tifs in correct order"""
    tif_paths = list(path.glob(f'layers/{sensor}*/*/*.tif'))
    
    if sensor == 'sentinel2':
        tif_paths = sorted(tif_paths, key=lambda p: (timestamp(p), S2_ORDER.index(p.parent.name)))
    else:
        tif_paths = sorted(tif_paths, key=timestamp)
    
    return tif_paths

def get_X(path):
    d = {}
    d['sentinel1'] = get_s1(path)
    d['sentinel2'] = get_s2(path)    
    return d


def get_date_path(path):
    task_id = path.parts[-1]
    return  f"{DATE_ROOT}/lfmc-v2/lfmc/windows/spatial_split/{task_id}/items.json"

def get_dates(path):
    items = json.load(open(path/'items.json'))
    groups = next(l for l in items if l['layer_name'] == 'sentinel2')['serialized_item_groups']
    ds = [pd.Timestamp(g[0]['geometry']['time_range'][0]) for g in groups]
    return torch.tensor([[d.day, d.month-1, d.year] for d in ds]).flip(0)

def get_tensor_img(arr): return TensorImage(center_crop(torch.tensor(np.stack(arr)), 32).flip(0))


def load_tensor_img(path, crop_size=32):
    arr = np.load(path)
    return TensorImage(center_crop(torch.tensor(np.stack(arr)), crop_size).flip(0))

def get_s2_img(r): return get_tensor_img(get_s2(r['path']))   # (12, 12, 32, 32)
def get_s1_img(r): return get_tensor_img(get_s1(r['path']))   # (12, 2, 32, 32)

def is_complete(p):
    return (len(get_sensor_tifs(p, 'sentinel2')) == 36 and   # 12 dates x 3 files
            len(get_sensor_tifs(p, 'sentinel1')) == 12)      # 12 dates x 1 file (vv_vh)
