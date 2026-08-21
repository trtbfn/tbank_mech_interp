"""
Eval-пайплайн: 5 доменных векторов x {0,32,128,256} x {plain, denoised, denoised_downstream}.
Метрики: dist-1/2/3 (fluency), perplexity (fluency), активация SAE-фичи домена (concept).
Выход: raw CSV + per-vector Pareto-графики + агрегированный нормализованный Pareto + gap-vs-alpha.

denoised_downstream — доведённая до конца идея из REPORT.md п.8. Первая версия (denoised_orth)
корректировала компоненту, ортогональную v, НА СЛОЕ ИНЪЕКЦИИ — но математически показано, что
эта компонента там вообще не зависит от alpha (h+alpha*v минус проекция на v == h минус
проекция на v для любого alpha), то есть чинить там нечего по построению. Реальное искажение
возникает НИЖЕ ПО ПОТОКУ, когда нелинейные слои обрабатывают изменённую активацию. Поэтому
здесь: стиринг на слое 6 не трогаем вообще (= plain), а корректируем последствия отдельным
denoiser'ом (denoiser_L8.pt, train_denoiser_downstream.py), применённым на слое 8.
"""
import contextlib
import csv

import torch
import torch.nn.functional as F

from sae_utils import load_model, load_autoencoder
from denoiser import Denoiser, ALPHA_MAX_COND
from make_plots import build_plots  # графики вынесены в make_plots.py (перерисовка без перезапуска)
from select_domain_vectors import NEUTRAL_PROMPTS, LAYER, LOCATION

HOOK_NAME = f"blocks.{LAYER}.hook_resid_post"
LAYER_CORRECT = 8
HOOK_CORRECT = f"blocks.{LAYER_CORRECT}.hook_resid_post"
ALPHAS = [32, 128, 256]
METHODS = ["plain", "denoised", "denoised_downstream"]
SEEDS = [0, 1, 2]
GEN_PROMPTS = NEUTRAL_PROMPTS
MAX_NEW_TOKENS = 30


def load_domain_vectors(device):
    data = torch.load("domain_vectors.pt", map_location=device)
    for v in data.values():
        v["vector"] = v["vector"].to(device)
    return data


def load_denoiser(path, device):
    ckpt = torch.load(path, map_location=device)
    d = Denoiser().to(device)
    d.load_state_dict(ckpt["state_dict"])
    d.eval()
    return d


def make_fwd_hooks(method, vec_unit, alpha, denoiser, denoiser_l8):
    alpha_norm = alpha / ALPHA_MAX_COND  # ДОЛЖЕН совпадать с нормировкой при обучении

    def inject_fn(resid, hook):
        return resid + alpha * vec_unit

    def inject_and_denoise_fn(resid, hook):
        return denoiser(resid + alpha * vec_unit, alpha_norm)

    def correct_downstream_fn(resid, hook):
        return denoiser_l8(resid, alpha_norm)

    if method == "plain":
        return [(HOOK_NAME, inject_fn)]
    elif method == "denoised":
        return [(HOOK_NAME, inject_and_denoise_fn)]
    elif method == "denoised_downstream":
        return [(HOOK_NAME, inject_fn), (HOOK_CORRECT, correct_downstream_fn)]
    raise ValueError(method)


def generate(model, prompt, fwd_hooks, seed):
    torch.manual_seed(seed)
    ctx = model.hooks(fwd_hooks=fwd_hooks) if fwd_hooks else contextlib.nullcontext()
    with ctx:
        out = model.generate(
            prompt, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=1.0,
            verbose=False, return_type="str",
        )
    return out[len(prompt):]


def bpe_tokens(model, text):
    """BPE-токены модели (id), а не naive .split() — иначе пунктуация ('"', ',' и т.п.)
    считается отдельными "словами" и искусственно завышает diversity на вырожденном тексте
    (пример: '"'"'"... даёт dist1=0.75 при split(), хотя текст явно зациклен)."""
    if not text.strip():
        return []
    return model.to_tokens(text, prepend_bos=False)[0].tolist()


def dist_n(model, texts, n):
    """Corpus-level diversity: доля уникальных n-грам среди всех сгенерированных текстов
    (пул по всем 24 генерациям условия) — общая мера разнообразия по условию."""
    grams = []
    for t in texts:
        toks = bpe_tokens(model, t)
        grams.extend(zip(*[toks[i:] for i in range(n)]))
    return len(set(grams)) / len(grams) if grams else 0.0


def repetition_rate(model, texts, n=3):
    """Per-sequence self-repetition: доля n-грам внутри КАЖДОЙ отдельной генерации, которые
    уже встречались раньше в этой же генерации (детектор зацикливания). В отличие от
    corpus-level dist_n, не размывается по батчу — одна зациклившаяся генерация не прячется
    среди разнообразных остальных 23."""
    rates = []
    for t in texts:
        toks = bpe_tokens(model, t)
        if len(toks) < n:
            continue
        grams = list(zip(*[toks[i:] for i in range(n)]))
        seen = set()
        repeated = 0
        for g in grams:
            if g in seen:
                repeated += 1
            seen.add(g)
        rates.append(repeated / len(grams))
    return sum(rates) / len(rates) if rates else 0.0


def perplexity_nll(model, prompt, continuation):
    full = prompt + continuation
    tokens = model.to_tokens(full)
    n_prompt = model.to_tokens(prompt).shape[1]
    if tokens.shape[1] <= n_prompt:
        return None
    with torch.no_grad():
        logits = model(tokens)
    logp = F.log_softmax(logits[0, n_prompt - 1:-1], dim=-1)
    target = tokens[0, n_prompt:]
    nll = -logp[torch.arange(len(target)), target]
    return nll.mean().item()


def concept_activation(model, autoencoder, device, atom, text):
    if not text.strip():
        return 0.0
    tokens = model.to_tokens(text)
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens, remove_batch_dim=True)
        resid = cache[HOOK_NAME].to(device)
        latents, _ = autoencoder.encode(resid)
    return latents[:, atom].mean().item()


def evaluate_condition(model, autoencoder, device, atom, fwd_hooks):
    gens, nlls = [], []
    for prompt in GEN_PROMPTS:
        for seed in SEEDS:
            cont = generate(model, prompt, fwd_hooks, seed)
            gens.append(cont)
            nll = perplexity_nll(model, prompt, cont)
            if nll is not None:
                nlls.append(nll)

    fluency_ppl = torch.tensor(nlls).mean().exp().item() if nlls else float("nan")
    d1, d2, d3 = dist_n(model, gens, 1), dist_n(model, gens, 2), dist_n(model, gens, 3)
    rep3 = repetition_rate(model, gens, n=3)
    concept = sum(concept_activation(model, autoencoder, device, atom, g) for g in gens) / len(gens)
    return {
        "perplexity": fluency_ppl, "dist1": d1, "dist2": d2, "dist3": d3, "repetition3": rep3,
        "concept": concept, "n_gens": len(gens),
        "example": gens[0][:120].replace("\n", " "),
    }


def safe_print(*args, **kwargs):
    text = " ".join(str(a) for a in args)
    try:
        print(text, **kwargs)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"), **kwargs)


def main():
    model, device = load_model()
    autoencoder = load_autoencoder(LOCATION, LAYER, device)
    domain_vectors = load_domain_vectors(device)
    denoiser = load_denoiser("denoiser.pt", device)
    denoiser_l8 = load_denoiser("denoiser_L8.pt", device)

    rows = []
    csv_file = open("eval_results.csv", "w", newline="", encoding="utf-8")
    writer = None

    def write_row(row):
        nonlocal writer
        rows.append(row)
        if writer is None:
            writer = csv.DictWriter(csv_file, fieldnames=list(row.keys()))
            writer.writeheader()
        writer.writerow(row)
        csv_file.flush()

    for domain, info in domain_vectors.items():
        atom = info["atom"]
        vec_unit = (info["vector"] / info["vector"].norm())
        safe_print(f"\n=== {domain} (atom={atom}) ===", flush=True)

        safe_print("  alpha=0 (baseline)", flush=True)
        res = evaluate_condition(model, autoencoder, device, atom, None)
        write_row({"domain": domain, "atom": atom, "alpha": 0, "method": "baseline", **res})
        safe_print(f"    ppl={res['perplexity']:.2f} dist1={res['dist1']:.3f} rep3={res['repetition3']:.3f} "
                   f"concept={res['concept']:.4f}", flush=True)

        for alpha in ALPHAS:
            for method in METHODS:
                safe_print(f"  alpha={alpha} method={method}", flush=True)
                fwd_hooks = make_fwd_hooks(method, vec_unit, alpha, denoiser, denoiser_l8)
                res = evaluate_condition(model, autoencoder, device, atom, fwd_hooks)
                write_row({"domain": domain, "atom": atom, "alpha": alpha, "method": method, **res})
                safe_print(f"    ppl={res['perplexity']:.2f} dist1={res['dist1']:.3f} rep3={res['repetition3']:.3f} "
                           f"concept={res['concept']:.4f}  ex: {res['example']!r}", flush=True)

    csv_file.close()
    print("\nsaved eval_results.csv", flush=True)

    build_plots(rows, domain_vectors.keys())


if __name__ == "__main__":
    main()
