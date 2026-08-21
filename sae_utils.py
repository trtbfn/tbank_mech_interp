"""Общие утилиты: загрузка модели GPT-2 и SAE (v5_32k) с кешем и быстрой параллельной закачкой."""
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import torch
import transformer_lens
import sparse_autoencoder

SAE_CACHE_DIR = os.path.join(os.path.dirname(__file__), "sae_cache")
N_DOWNLOAD_THREADS = 16


def _download_range(url, start, end, dest_path):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req) as resp:
        data = resp.read()
    with open(dest_path, "r+b") as f:
        f.seek(start)
        f.write(data)


def download_sae_weights(location, layer_index, family="v5_32k"):
    """Скачивает .pt по HTTPS параллельными range-запросами (az:// через blobfile
    сильно троттлится на этой сети, ~40KB/s; параллельные потоки дают ~8x)."""
    os.makedirs(SAE_CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(SAE_CACHE_DIR, f"{family}_{location}_{layer_index}.pt")
    if os.path.exists(cache_path):
        return cache_path

    url = (
        f"https://openaipublic.blob.core.windows.net/sparse-autoencoder/gpt2-small"
        f"/{location}_{family}/autoencoders/{layer_index}.pt"
    )
    with urllib.request.urlopen(url) as resp:
        total_size = int(resp.headers["Content-Length"])
    print(f"  downloading {url} ({total_size/1e6:.1f} MB) with {N_DOWNLOAD_THREADS} threads...", flush=True)

    tmp_path = cache_path + ".part"
    with open(tmp_path, "wb") as f:
        f.truncate(total_size)

    chunk_size = -(-total_size // N_DOWNLOAD_THREADS)
    ranges = [
        (i, min(i + chunk_size - 1, total_size - 1))
        for i in range(0, total_size, chunk_size)
    ]
    with ThreadPoolExecutor(max_workers=N_DOWNLOAD_THREADS) as ex:
        futures = [ex.submit(_download_range, url, s, e, tmp_path) for s, e in ranges]
        for fut in futures:
            fut.result()

    os.replace(tmp_path, cache_path)
    print("  download complete.", flush=True)
    return cache_path


def load_model(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = transformer_lens.HookedTransformer.from_pretrained(
        "gpt2", center_writing_weights=False
    ).to(device)
    return model, device


def load_autoencoder(location, layer_index, device):
    path = download_sae_weights(location, layer_index)
    state_dict = torch.load(path, map_location=device)
    autoencoder = sparse_autoencoder.Autoencoder.from_state_dict(state_dict).to(device)
    return autoencoder
