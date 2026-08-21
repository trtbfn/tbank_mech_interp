"""
Обучение denoiser'а для КОРРЕКЦИИ НИЖЕ ПО ПОТОКУ (слой 8), а не на слое инъекции (6).

Причина: математически показано (см. REPORT.md, п.8), что ортогональная-к-v компонента
активации НА СЛОЕ ИНЪЕКЦИИ вообще не зависит от alpha — h+alpha*v минус проекция на v это
ровно h минус проекция на v, для любого alpha. То есть "побочного ущерба" в этой точке
попросту не существует по построению; чинить там нечего. Реальное искажение появляется
дальше, когда нелинейные слои 7+ обрабатывают изменённую (вдоль v) активацию.

Схема данных: для каждого предложения прогоняем модель ДВАЖДЫ —
    (a) без вмешательства -> h8_clean  (чистая активация слоя 8)
    (b) с хуком h+alpha*u на слое 6 (u — случайное направление, alpha ~ U[0,300],
        как и раньше — без утечки настоящих validation-векторов v) -> h8_corrupted
denoiser учится: h8_corrupted, alpha/ALPHA_MAX -> h8_clean.
"""
import torch
import torch.nn as nn

from sae_utils import load_model
from denoiser import Denoiser, ALPHA_MAX_COND
from corpus import build_corpus

LAYER_INJECT = 6
LAYER_CORRECT = 8
HOOK_INJECT = f"blocks.{LAYER_INJECT}.hook_resid_post"
HOOK_CORRECT = f"blocks.{LAYER_CORRECT}.hook_resid_post"
N_EPOCHS = 300
BATCH_SIZE = 256
LR = 1e-3
VAL_FRACTION = 0.1
OUTPUT_PATH = "denoiser_L8.pt"


def collect_paired_activations(model, device, sentences):
    corrupted_list, clean_list, alpha_norm_list = [], [], []
    with torch.no_grad():
        for s in sentences:
            tokens = model.to_tokens(s)

            _, clean_cache = model.run_with_cache(tokens, names_filter=HOOK_CORRECT)
            h8_clean = clean_cache[HOOK_CORRECT][0].to(device)  # [seq, d_model]

            alpha = torch.rand(1).item() * ALPHA_MAX_COND
            u = torch.randn(model.cfg.d_model, device=device)
            u = u / u.norm()

            def hook_fn(resid, hook, alpha=alpha, u=u):
                return resid + alpha * u

            with model.hooks(fwd_hooks=[(HOOK_INJECT, hook_fn)]):
                _, corrupt_cache = model.run_with_cache(tokens, names_filter=HOOK_CORRECT)
            h8_corrupt = corrupt_cache[HOOK_CORRECT][0].to(device)

            corrupted_list.append(h8_corrupt)
            clean_list.append(h8_clean)
            alpha_norm_list.append(
                torch.full((h8_clean.shape[0], 1), alpha / ALPHA_MAX_COND, device=device)
            )
    return torch.cat(corrupted_list), torch.cat(clean_list), torch.cat(alpha_norm_list)


def main():
    model, device = load_model()
    sentences = build_corpus()
    print(f"corpus: {len(sentences)} sentences", flush=True)

    corrupted, clean, alpha_norm = collect_paired_activations(model, device, sentences)
    print(f"collected pairs: {corrupted.shape}", flush=True)

    n = corrupted.shape[0]
    perm = torch.randperm(n)
    corrupted, clean, alpha_norm = corrupted[perm], clean[perm], alpha_norm[perm]
    n_val = max(1, int(n * VAL_FRACTION))

    c_val, c_train = corrupted[:n_val], corrupted[n_val:]
    cl_val, cl_train = clean[:n_val], clean[n_val:]
    a_val, a_train = alpha_norm[:n_val], alpha_norm[n_val:]
    print(f"train: {c_train.shape[0]} tokens, val: {c_val.shape[0]} tokens", flush=True)

    denoiser = Denoiser(d_model=corrupted.shape[1]).to(device)
    opt = torch.optim.Adam(denoiser.parameters(), lr=LR)

    n_train = c_train.shape[0]
    for epoch in range(N_EPOCHS):
        denoiser.train()
        perm = torch.randperm(n_train, device=device)
        total_loss = 0.0
        for i in range(0, n_train, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            pred = denoiser(c_train[idx], a_train[idx])
            loss = nn.functional.mse_loss(pred, cl_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * idx.shape[0]
        train_loss = total_loss / n_train

        if epoch % 20 == 0 or epoch == N_EPOCHS - 1:
            denoiser.eval()
            with torch.no_grad():
                pred = denoiser(c_val, a_val)
                val_loss = nn.functional.mse_loss(pred, cl_val).item()
            print(f"epoch {epoch:4d}  train_mse={train_loss:.2f}  val_mse={val_loss:.2f}", flush=True)

    torch.save({
        "state_dict": denoiser.state_dict(),
        "layer_inject": LAYER_INJECT, "layer_correct": LAYER_CORRECT,
        "hook_correct": HOOK_CORRECT, "alpha_max_cond": ALPHA_MAX_COND,
    }, OUTPUT_PATH)
    print(f"saved denoiser to {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
