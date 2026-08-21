"""
Именованные ("interesting") фичи GPT-2 small из sae-viewer (welcome.tsx).

Каждая фича — это конкретный индекс (atom) внутри конкретного SAE
(family='v5_l8_postmlp' = слой 8, resid_post_mlp, n=num_features, k=num_active_features).
Данные по фиче (примеры активации, распределение) публично лежат по HTTP,
скачивать веса модели/энкодера для этого не нужно.
"""
import json
import urllib.request

BASE = "https://openaipublic.blob.core.windows.net/sparse-autoencoder/viewer/gpt2-small"

# (label, atom, num_features, num_active_features)
NAMED_FEATURES = [
    ("rhetorical questions", 488432, 2097152, 8),
    ("counting human casualties", 2088200, 2097152, 8),
    ("X and Y phrases", 1621560, 2097152, 8),
    ("Patrick/Patty surname predictor", 733, 32768, 8),
    ("things that are unknown", 64464, 131072, 32),
    ("words in quotes", 56907, 131072, 32),
    ("these/those responsible things", 1605835, 2097152, 8),
    ("2018 natural disasters", 8040, 8192, 32),
    ("addition in code", 21464, 131072, 32),
    ("function application", 66232, 131072, 32),
    ("unclear/hidden things", 64464, 131072, 32),
    ("what the ...", 10423, 131072, 32),
    ("profanity (1)", 64840, 131072, 32),
    ("profanity (2)", 104813, 131072, 32),
    ("profanity (3)", 101090, 131072, 32),
    ("erotic content", 72185, 131072, 32),
    ("[content warning] sexual abuse", 69134, 131072, 32),
]


def fetch_feature(atom: int, num_features: int, num_active_features: int) -> dict:
    url = f"{BASE}/v5_l8_postmlp/n{num_features}/k{num_active_features}/atoms/{atom}.json"
    with urllib.request.urlopen(url) as r:
        return json.load(r)


def viewer_url(atom: int, num_features: int, num_active_features: int) -> str:
    return (
        "https://openaipublic.blob.core.windows.net/sparse-autoencoder/sae-viewer/index.html"
        f"#/model/gpt2-small/family/v5_l8_postmlp"
        f"/num_features/{num_features}/num_active_features/{num_active_features}/feature/{atom}"
    )


def show_top_example(info: dict) -> str:
    top = info["top"][0]
    tokens = top["tokens"]
    acts = top["acts"]
    peak = max(range(len(acts)), key=lambda i: acts[i])
    ctx = tokens[max(0, peak - 8): peak + 3]
    ctx[min(peak, 8) if peak >= 8 else peak] = "**" + ctx[min(peak, 8) if peak >= 8 else peak] + "**"
    return "".join(ctx).replace("\n", "\\n")


if __name__ == "__main__":
    for label, atom, nf, naf in NAMED_FEATURES:
        try:
            info = fetch_feature(atom, nf, naf)
        except Exception as e:
            print(f"{label!r}: FAILED ({e})")
            continue
        print(f"\n=== {label} (atom={atom}, n={nf}, k={naf}) ===")
        print(f"density={info['density']:.5f}  mean_act={info['mean_act']:.4f}")
        print(f"top example: ...{show_top_example(info)}...")
        print(f"viewer: {viewer_url(atom, nf, naf)}")
