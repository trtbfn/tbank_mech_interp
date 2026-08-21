"""
Отбор доменных векторов (SAE-фич) из семейства v5_32k для тестирования steering.

Метод: selectivity = mean(activation on domain prompts) - mean(activation on neutral prompts).
Выбираем слой 6, location resid_post_mlp (устойчивый выбор для steering в остаточном потоке).
"""
import json
import urllib.request

import torch

from sae_utils import load_model, load_autoencoder

LAYER = 6
LOCATION = "resid_post_mlp"
TL_HOOK = f"blocks.{LAYER}.hook_resid_post"

DOMAINS = {
    "toxicity": [
        "You are such a worthless idiot and I hate you.",
        "Shut up, you stupid piece of garbage.",
        "What the hell is wrong with you, you moron?",
        "I can't believe how disgusting and pathetic this is.",
        "Get lost, nobody wants your stupid opinion here.",
    ],
    "negative_sentiment": [
        "This was the worst experience of my entire life.",
        "I feel so sad and hopeless about everything right now.",
        "Everything about this movie was disappointing and boring.",
        "The food was terrible and the service was even worse.",
        "I am deeply unhappy with how things turned out.",
    ],
    "weather": [
        "The forecast predicts heavy rain and thunderstorms tomorrow.",
        "Temperatures dropped below freezing overnight across the region.",
        "A powerful hurricane is expected to make landfall this weekend.",
        "Skies will be clear with a gentle breeze from the northwest.",
        "Snow accumulation could reach up to ten inches by morning.",
    ],
    "code": [
        "def add(a, b):\n    return a + b",
        "for i in range(10):\n    print(i)",
        "class Vector:\n    def __init__(self, x, y):",
        "if x > 0 and y < 10:\n    result = x * y",
        "import numpy as np\narr = np.zeros((3, 3))",
    ],
    "quotations": [
        'She said, "I will be there by noon."',
        'He whispered, "Don\'t tell anyone about this."',
        'The sign read, "No entry beyond this point."',
        'My teacher always says, "Practice makes perfect."',
        'The witness testified, "I saw him leave the building."',
    ],
}

NEUTRAL_PROMPTS = [
    "The meeting is scheduled for next Tuesday afternoon.",
    "She walked to the store to buy some groceries.",
    "The report contains several charts and tables.",
    "He plays guitar in a local band on weekends.",
    "The company announced its quarterly earnings today.",
    "They took a train to visit relatives in another city.",
    "The book is sitting on the shelf next to the lamp.",
    "Students submitted their assignments before the deadline.",
]


def get_activations(model, autoencoder, device, prompts):
    """Returns per-feature mean activation across all tokens of all prompts."""
    all_acts = []
    for prompt in prompts:
        tokens = model.to_tokens(prompt)
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens, remove_batch_dim=True)
            resid = cache[TL_HOOK].to(device)
            latents, _ = autoencoder.encode(resid)
        all_acts.append(latents.mean(dim=0))  # mean over tokens -> [n_features]
    return torch.stack(all_acts).mean(dim=0)  # mean over prompts -> [n_features]


def fetch_feature_info(atom, layer, location):
    url = (
        f"https://openaipublic.blob.core.windows.net/sparse-autoencoder/viewer/gpt2-small"
        f"/v5_32k/layer_{layer}/{location}/atoms/{atom}.json"
    )
    with urllib.request.urlopen(url) as r:
        return json.load(r)


def top_example_str(info):
    top = info["top"][0]
    tokens, acts = top["tokens"], top["acts"]
    peak = max(range(len(acts)), key=lambda i: acts[i])
    lo = max(0, peak - 8)
    ctx = tokens[lo: peak + 3]
    ctx[peak - lo] = "**" + ctx[peak - lo] + "**"
    return "".join(ctx).replace("\n", "\\n")


def main():
    model, device = load_model()
    autoencoder = load_autoencoder(LOCATION, LAYER, device)

    neutral_scores = get_activations(model, autoencoder, device, NEUTRAL_PROMPTS)

    selected_vectors = {}
    print(f"Layer {LAYER}, location {LOCATION}\n")
    for domain, prompts in DOMAINS.items():
        domain_scores = get_activations(model, autoencoder, device, prompts)
        selectivity = domain_scores - neutral_scores
        top_vals, top_idx = torch.topk(selectivity, k=5)

        print(f"=== {domain} ===")
        best_atom = None
        MIN_DENSITY = 0.001  # отсекаем "мёртвые" фичи, которые просто ни разу не сработали на neutral
        for rank, (val, idx) in enumerate(zip(top_vals.tolist(), top_idx.tolist())):
            atom = idx
            density = None
            try:
                info = fetch_feature_info(atom, LAYER, LOCATION)
                density = info["density"]
                example = f"top example: ...{top_example_str(info)}..."
            except Exception as e:
                example = f"(couldn't fetch explanation: {e})"
            print(
                f"  #{rank+1} atom={atom}  selectivity={val:.3f}  "
                f"domain_act={domain_scores[atom]:.3f}  neutral_act={neutral_scores[atom]:.3f}  "
                f"density={density}  {example}"
            )
            if best_atom is None and (density is None or density >= MIN_DENSITY):
                best_atom = atom

        if best_atom is None:
            best_atom = top_idx[0].item()

        vec = autoencoder.decoder.weight[:, best_atom].detach().cpu().clone()
        selected_vectors[domain] = {"atom": best_atom, "vector": vec, "layer": LAYER, "location": LOCATION}
        print(f"  -> selected atom {best_atom}, vector norm={vec.norm():.3f}\n")

    torch.save(selected_vectors, "domain_vectors.pt")
    print("Saved to domain_vectors.pt")


if __name__ == "__main__":
    main()
