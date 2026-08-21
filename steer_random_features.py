"""
Берём N случайных фич из SAE (v5_32k, layer 6, resid_post_mlp),
прибавляем их вектор к residual stream с разными alpha и смотрим,
как меняется генерация GPT-2.
"""
import os
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import torch
import transformer_lens
import sparse_autoencoder

LAYER = 6
LOCATION = "resid_post_mlp"
HOOK_NAME = f"blocks.{LAYER}.hook_resid_post"
SEED = 0
N_VECTORS = 5
ALPHAS = [0, 200, 800]
PROMPT = "I think that"
MAX_NEW_TOKENS = 30
OUTPUT_PATH = "random_domain_vectors.pt"

SAE_CACHE_DIR = "sae_cache"
N_DOWNLOAD_THREADS = 16


def _download_range(url, start, end, dest_path):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req) as resp:
        data = resp.read()
    with open(dest_path, "r+b") as f:
        f.seek(start)
        f.write(data)


def download_sae_weights(location, layer_index):
    """Скачиваем .pt по HTTPS параллельными range-запросами (одиночное соединение к этому
    Azure blob сильно троттлится на этой сети ~40KB/s; N параллельных потоков дают ~8x)."""
    os.makedirs(SAE_CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(SAE_CACHE_DIR, f"v5_32k_{location}_{layer_index}.pt")
    if os.path.exists(cache_path):
        return cache_path

    url = (
        f"https://openaipublic.blob.core.windows.net/sparse-autoencoder/gpt2-small"
        f"/{location}_v5_32k/autoencoders/{layer_index}.pt"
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


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/5] loading model on {device}...", flush=True)
    model = transformer_lens.HookedTransformer.from_pretrained(
        "gpt2", center_writing_weights=False
    ).to(device)
    print("[2/5] model loaded, downloading SAE weights...", flush=True)

    sae_path = download_sae_weights(LOCATION, LAYER)
    state_dict = torch.load(sae_path, map_location=device)
    print("[3/5] SAE weights downloaded, building autoencoder...", flush=True)
    autoencoder = sparse_autoencoder.Autoencoder.from_state_dict(state_dict).to(device)
    print("[4/5] autoencoder ready, starting generation loop...", flush=True)

    n_features = autoencoder.decoder.weight.shape[1]
    rng = random.Random(SEED)
    atoms = rng.sample(range(n_features), N_VECTORS)

    tokens = model.to_tokens(PROMPT)
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens, remove_batch_dim=True)
    typical_norm = cache[HOOK_NAME].norm(dim=-1).mean().item()
    print(f"Layer {LAYER}, {LOCATION}. Typical residual norm at this layer: {typical_norm:.2f}")
    print(f"Random atoms (seed={SEED}): {atoms}\n")

    saved_vectors = {}
    for atom_i, atom in enumerate(atoms):
        print(f"[5/5] atom {atom_i+1}/{len(atoms)} = {atom}", flush=True)
        vec = autoencoder.decoder.weight[:, atom].detach().cpu().clone()
        vec_unit = (vec / vec.norm()).to(device)
        print(f"=== atom {atom}  (raw decoder col norm={vec.norm():.3f}) ===")

        for alpha in ALPHAS:
            def hook_fn(resid, hook, vec_unit=vec_unit, alpha=alpha):
                return resid + alpha * vec_unit

            with model.hooks(fwd_hooks=[(HOOK_NAME, hook_fn)]):
                out = model.generate(
                    PROMPT,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    verbose=False,
                    return_type="str",
                )
            print(f"  alpha={alpha:>3}: {out!r}")
        print()

        saved_vectors[atom] = {
            "vector": vec,
            "vector_unit": vec_unit.cpu(),
            "layer": LAYER,
            "location": LOCATION,
        }

    torch.save(saved_vectors, OUTPUT_PATH)
    print(f"Saved {len(saved_vectors)} vectors to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
