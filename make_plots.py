"""
Построение всех графиков из eval_results.csv.

Вынесено из eval_steering.py отдельным модулем, чтобы графики можно было
перерисовывать (менять компоновку, масштабы) без 20-минутного перезапуска генерации.
eval_steering.py импортирует build_plots отсюда — единый источник правды.

Запуск напрямую перерисовывает графики из уже посчитанного CSV:
    python make_plots.py
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHAS = [32, 128, 256]
METHODS = ["plain", "denoised", "denoised_downstream"]
METHOD_COLORS = {"plain": "tab:red", "denoised": "tab:blue", "denoised_downstream": "tab:green"}
METHOD_LABELS = {
    "plain": "plain (h + α·v)",
    "denoised": "denoised (слой 6)",
    "denoised_downstream": "denoised_downstream (слой 8)",
}
NUMERIC = ("perplexity", "dist1", "dist2", "dist3", "repetition3", "concept")
COLLAPSE_REP3 = 0.3  # порог, выше которого генерация считается зациклившейся


def load_rows(path="eval_results.csv"):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["alpha"] = int(r["alpha"])
            for k in NUMERIC:
                if k in r and r[k] != "":
                    r[k] = float(r[k])
            rows.append(r)
    return rows


def _stdev(vals):
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5


def build_plots(rows, domains):
    domains = list(domains)
    by_domain = {d: [r for r in rows if r["domain"] == d] for d in domains}

    # 1. per-vector Pareto: сетка 2 в ряд, чтобы панели были читаемого размера
    ncols = 2
    nrows = -(-len(domains) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 5.0 * nrows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, domain in zip(axes, domains):
        collapse_marked = False  # флаг легенды свой для каждой панели
        drows = by_domain[domain]
        baseline = next(r for r in drows if r["method"] == "baseline")
        ax.scatter(
            [baseline["perplexity"]], [baseline["concept"]],
            color="black", marker="*", s=220, zorder=5, label="baseline (α=0)",
        )
        for m_i, method in enumerate(METHODS):
            mrows = sorted([r for r in drows if r["method"] == method], key=lambda r: r["alpha"])
            if not mrows:
                continue
            xs = [baseline["perplexity"]] + [r["perplexity"] for r in mrows]
            ys = [baseline["concept"]] + [r["concept"] for r in mrows]
            ax.plot(xs, ys, "o-", color=METHOD_COLORS[method], label=METHOD_LABELS[method],
                    linewidth=1.8, markersize=6)
            for r in mrows:
                # смещаем подписи по методам, иначе они накладываются в общих точках (concept=0)
                ax.annotate(f"α={r['alpha']}", (r["perplexity"], r["concept"]), fontsize=8,
                            xytext=(4, 4 + 9 * m_i), textcoords="offset points")
                # ВАЖНО: у зациклившегося текста perplexity ПАДАЕТ, и точка уезжает влево —
                # без этой пометки коллапс на графике выглядел бы как лучший результат
                if r["repetition3"] > COLLAPSE_REP3:
                    ax.scatter([r["perplexity"]], [r["concept"]], s=260, facecolors="none",
                               edgecolors="black", linewidths=1.6, marker="o", zorder=6,
                               label="коллапс: зацикливание (rep3 > 0.3)" if not collapse_marked else None)
                    collapse_marked = True
        # perplexity меняется на 3 порядка (6 … 8000) — на линейной шкале точки слипаются
        ax.set_xscale("log")
        ax.set_xlabel("perplexity, лог. шкала (левее = связнее текст)")
        ax.set_ylabel("concept activation (выше = сильнее эффект)")
        ax.set_title(domain, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="best")

    for ax in axes[len(domains):]:
        ax.axis("off")

    fig.suptitle(
        "Парето-фронт по каждому вектору: идеальная точка — верхний левый угол (сильный эффект при сохранённой связности).\n"
        "Точки в чёрной окружности — зацикливание: там низкая perplexity означает не качество, а вырожденный повтор (см. §3)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig("pareto_per_vector.png", dpi=130)
    plt.close(fig)

    # 2. агрегированный нормализованный Парето
    norm_points = {m: {a: [] for a in ALPHAS} for m in METHODS}
    fluency_points = {m: {a: [] for a in ALPHAS} for m in METHODS}
    for domain in domains:
        drows = by_domain[domain]
        baseline = next(r for r in drows if r["method"] == "baseline")
        c_min = baseline["concept"]
        c_max = max(r["concept"] for r in drows)
        denom = (c_max - c_min) if c_max > c_min else 1.0
        for method in METHODS:
            for alpha in ALPHAS:
                match = [r for r in drows if r["method"] == method and r["alpha"] == alpha]
                if not match:
                    continue
                r = match[0]
                norm_points[method][alpha].append((r["concept"] - c_min) / denom)
                fluency_points[method][alpha].append(r["perplexity"])

    fig, ax = plt.subplots(figsize=(8, 6))
    for method in METHODS:
        xs, ys, yerr = [], [], []
        for alpha in ALPHAS:
            vals, fl = norm_points[method][alpha], fluency_points[method][alpha]
            if not vals:
                continue
            xs.append(sum(fl) / len(fl))
            ys.append(sum(vals) / len(vals))
            yerr.append(_stdev(vals))
        ax.errorbar(xs, ys, yerr=yerr, fmt="o-", color=METHOD_COLORS[method],
                    label=METHOD_LABELS[method], capsize=4, linewidth=1.8)
        for alpha, x, y in zip(ALPHAS, xs, ys):
            ax.annotate(f"α={alpha}", (x, y), fontsize=9, xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("средняя perplexity по 5 доменам (левее = связнее)")
    ax.set_ylabel("нормализованный concept (0 = baseline, 1 = лучший наблюдавшийся)")
    ax.set_title("Агрегированный Парето-фронт\n(усреднение по 5 векторам, усы = std между доменами)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig("pareto_aggregated.png", dpi=130)
    plt.close(fig)

    # 3. разрыв по fluency относительно plain
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in ("denoised", "denoised_downstream"):
        gap_means = []
        for alpha in ALPHAS:
            gaps = []
            for domain in domains:
                drows = by_domain[domain]
                p_plain = [r for r in drows if r["method"] == "plain" and r["alpha"] == alpha]
                p_den = [r for r in drows if r["method"] == method and r["alpha"] == alpha]
                if p_plain and p_den:
                    gaps.append(p_den[0]["perplexity"] - p_plain[0]["perplexity"])
            gap_means.append(sum(gaps) / len(gaps) if gaps else 0.0)
        ax.plot(ALPHAS, gap_means, "o-", color=METHOD_COLORS[method],
                label=METHOD_LABELS[method], linewidth=1.8)
    ax.axhline(0, color="gray", linewidth=1.0)
    ax.set_xticks(ALPHAS)
    ax.set_xlabel("alpha")
    ax.set_ylabel("perplexity(метод) − perplexity(plain)")
    ax.set_title("Ниже нуля = коррекция даёт более связный текст, чем сырой стиринг")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig("gap_vs_alpha.png", dpi=130)
    plt.close(fig)

    print("saved pareto_per_vector.png, pareto_aggregated.png, gap_vs_alpha.png", flush=True)


if __name__ == "__main__":
    rows = load_rows()
    domains = list(dict.fromkeys(r["domain"] for r in rows))
    build_plots(rows, domains)
