import torch
import blobfile as bf
import transformer_lens
import sparse_autoencoder

# 1. Загружаем GPT-2 small (12 слоёв) через transformer_lens.
#    Веса скачиваются автоматически с HuggingFace Hub (это тот же checkpoint,
#    на который ссылается репозиторий openai/sparse_autoencoder).
model = transformer_lens.HookedTransformer.from_pretrained(
    "gpt2", center_writing_weights=False
)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

print(f"Model loaded: {model.cfg.n_layers} layers, d_model={model.cfg.d_model}")

prompt = "This is an example of a prompt that"
tokens = model.to_tokens(prompt)
with torch.no_grad():
    logits, activation_cache = model.run_with_cache(tokens, remove_batch_dim=True)

layer_index = 6
location = "resid_post_mlp"

transformer_lens_loc = {
    "mlp_post_act": f"blocks.{layer_index}.mlp.hook_post",
    "resid_delta_attn": f"blocks.{layer_index}.hook_attn_out",
    "resid_post_attn": f"blocks.{layer_index}.hook_resid_mid",
    "resid_delta_mlp": f"blocks.{layer_index}.hook_mlp_out",
    "resid_post_mlp": f"blocks.{layer_index}.hook_resid_post",
}[location]

# 2. Скачиваем и загружаем SAE для этого слоя/локации.
with bf.BlobFile(sparse_autoencoder.paths.v5_32k(location, layer_index), mode="rb") as f:
    state_dict = torch.load(f, map_location=device)
    autoencoder = sparse_autoencoder.Autoencoder.from_state_dict(state_dict)
    autoencoder.to(device)

input_tensor = activation_cache[transformer_lens_loc].to(device)

with torch.no_grad():
    latent_activations, info = autoencoder.encode(input_tensor)
    reconstructed_activations = autoencoder.decode(latent_activations, info)

normalized_mse = (reconstructed_activations - input_tensor).pow(2).sum(dim=1) / (
    input_tensor
).pow(2).sum(dim=1)
print(location, "layer", layer_index, "normalized_mse per token:", normalized_mse)

# 3. "Векторы" (фичи) — это столбцы декодера: autoencoder.decoder.weight имеет форму
#    [d_model, n_features]. latent_activations имеет форму [n_tokens, n_features] —
#    показывает, насколько сильно каждая фича активна на каждом токене промпта.
print("latent_activations shape:", latent_activations.shape)
print("decoder weight shape:", autoencoder.decoder.weight.shape)

# Топ-5 самых активных фичей на последнем токене промпта — пример отбора "по активации".
last_token_acts = latent_activations[-1]
top_vals, top_idx = torch.topk(last_token_acts, k=5)
print("\nTop-5 active features on last token:")
for val, idx in zip(top_vals.tolist(), top_idx.tolist()):
    print(f"  feature #{idx}: activation={val:.3f}")
