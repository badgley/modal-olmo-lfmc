import modal, urllib.request

URL = "https://storage.googleapis.com/ai2-olmoearth-projects-public-data/projects/lfmc/20251029/dataset.tar"
app = modal.App("lfmc-download")
vol = modal.Volume.from_name("lfmc-data", create_if_missing=True)

@app.function(volumes={"/data": vol}, timeout=2*60*60)
def download():
    urllib.request.urlretrieve(URL, "/data/dataset.tar")
    vol.commit()

@app.local_entrypoint()
def main():
    download.remote()
