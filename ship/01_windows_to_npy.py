#| default_exp windows_to_npy

#| hide
from pathlib import Path
import re
import shutil, subprocess
import tarfile

import modal
import numpy as np
import pandas as pd

from modal_lfmc.load import * # for development only


def unpack_to_npy(*,read_from, prefix, write_root, trial=False):
    paths = Path(read_from).glob(f"task_{prefix}*")
    print(f"prefix: {prefix}")    
    rows = []
    if trial:
        paths = list(paths)[:2]
    for path in paths:
        if is_complete(path):
            split = get_split(path)
            out_dir = Path(write_root) / split / path.stem
            out_dir.mkdir(parents=True, exist_ok=True)
            
            s1_arr = get_s1_img(dict(path=path)).numpy()
            np.save(out_dir / 'sentinel1.npy', s1_arr)
        
            s2_arr = get_s2_img(dict(path=path)).numpy()
            np.save(out_dir / 'sentinel2.npy', s2_arr)
            rows.append(dict(
                task=path.name,
                split=split,
                lfmc=get_label(load_label_data(path)),
                ts=get_dates(path).tolist()))
    return rows

app = modal.App("lfmc-data-munge")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pandas", "fastai", "rasterio")
    .add_local_python_source("modal_lfmc")
)

vol = modal.Volume.from_name("lfmc-data")
vol_v2 = modal.Volume.from_name("lfmc-v2")

@app.function(image=image, volumes={'/mnt/lfmc-v2': vol_v2}, cpu=1.0, timeout=3*3600)
def preprocess(prefix, trial=False):
    result = unpack_to_npy(read_from='/mnt/lfmc-v2/lfmc/windows/spatial_split', prefix=prefix, write_root='/mnt/lfmc-v2', trial=trial)
    vol_v2.commit() 
    return result


@app.local_entrypoint()
def main():
    prefixes = [f"{i:02x}" for i in range(256)]
    results = list(preprocess.map(prefixes))
    records = [record for partition in results for record in partition]
    pd.DataFrame(records).to_csv('npy-records.csv', index=False)
