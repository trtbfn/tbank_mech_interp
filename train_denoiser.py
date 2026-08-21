"""
Обучение denoiser'а на residual stream (layer 6, resid_post_mlp).

Corruption model СОВПАДАЕТ по форме с инференсом (h + alpha*v), а не абстрактная
интерполяция — иначе denoiser никогда не видит ничего похожего на то, что реально получит
на тесте:
    corrupted = h + alpha*u,  alpha ~ U[0, ALPHA_MAX_COND],  u ~ случайное единичное направление
    h_hat = denoiser(corrupted, alpha / ALPHA_MAX_COND)
    L = || h - h_hat ||_2^2

u — СЛУЧАЙНОЕ направление на каждом шаге, не настоящий validation-вектор v (denoiser не должен
знать про домены, на которых его будут проверять — см. corpus.py), но alpha явно передаётся
как conditioning-вход (см. denoiser.py) — без этого сеть физически не может научиться давать
разную по силе коррекцию для alpha=32 и alpha=256 (это и была причина знакопеременных
результатов в предыдущей версии: на инференсе всегда передавался захардкоженный t=1).

ВАЖНО: корпус (corpus.py) НЕ содержит предложений из DOMAINS (validation-векторов) —
denoiser не должен видеть, на чём его будут валидировать.
"""
import torch
import torch.nn as nn

from sae_utils import load_model
from denoiser import Denoiser, ALPHA_MAX_COND
from corpus import build_corpus

LAYER = 6
HOOK_NAME = f"blocks.{LAYER}.hook_resid_post"
N_EPOCHS = 300
BATCH_SIZE = 256
LR = 1e-3
VAL_FRACTION = 0.1
OUTPUT_PATH = "denoiser.pt"


def collect_activations(model, device, sentences):
    acts = []
    with torch.no_grad():
        for s in sentences:
            tokens = model.to_tokens(s)
            _, cache = model.run_with_cache(tokens, remove_batch_dim=True)
            acts.append(cache[HOOK_NAME].to(device))
    return torch.cat(acts, dim=0)  # [N_tokens, d_model]


def main():
    model, device = load_model()
    sentences = build_corpus()
    print(f"corpus: {len(sentences)} sentences", flush=True)

    h = collect_activations(model, device, sentences)
    print(f"collected activations: {h.shape}", flush=True)

    perm = torch.randperm(h.shape[0])
    h = h[perm]
    n_val = max(1, int(h.shape[0] * VAL_FRACTION))
    h_val, h_train = h[:n_val], h[n_val:]
    print(f"train: {h_train.shape[0]} tokens, val: {h_val.shape[0]} tokens", flush=True)

    print(f"ALPHA_MAX_COND={ALPHA_MAX_COND}", flush=True)

    def corrupt(batch):
        alpha = torch.rand(batch.shape[0], 1, device=device) * ALPHA_MAX_COND
        u = torch.randn_like(batch)
        u = u / u.norm(dim=-1, keepdim=True)
        corrupted = batch + alpha * u
        alpha_norm = alpha / ALPHA_MAX_COND
        return corrupted, alpha_norm

    denoiser = Denoiser(d_model=h.shape[1]).to(device)
    opt = torch.optim.Adam(denoiser.parameters(), lr=LR)

    n_train = h_train.shape[0]
    for epoch in range(N_EPOCHS):
        denoiser.train()
        perm = torch.randperm(n_train, device=device)
        total_loss = 0.0
        for i in range(0, n_train, BATCH_SIZE):
            batch = h_train[perm[i:i + BATCH_SIZE]]
            corrupted, alpha_norm = corrupt(batch)
            pred = denoiser(corrupted, alpha_norm)
            loss = nn.functional.mse_loss(pred, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * batch.shape[0]
        train_loss = total_loss / n_train

        if epoch % 20 == 0 or epoch == N_EPOCHS - 1:
            denoiser.eval()
            with torch.no_grad():
                corrupted, alpha_norm = corrupt(h_val)
                pred = denoiser(corrupted, alpha_norm)
                val_loss = nn.functional.mse_loss(pred, h_val).item()
            print(f"epoch {epoch:4d}  train_mse={train_loss:.2f}  val_mse={val_loss:.2f}", flush=True)

    torch.save({
        "state_dict": denoiser.state_dict(), "layer": LAYER, "hook": HOOK_NAME,
        "alpha_max_cond": ALPHA_MAX_COND,
    }, OUTPUT_PATH)
    print(f"saved denoiser to {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
