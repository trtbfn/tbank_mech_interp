"""
Картинка для §4 (валидация plain steering): как растёт эффект и как деградирует текст
при увеличении alpha. Строится из уже посчитанного eval_results.csv (метод plain),
без повторного прогона модели.
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS = []
with open("eval_results.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        ROWS.append(r)

# baseline (alpha=0) общий для всех методов, plain — интересующий нас метод
by_domain = defaultdict(list)
for r in ROWS:
    if r["method"] in ("baseline", "plain"):
        by_domain[r["domain"]].append(r)

for d in by_domain:
    by_domain[d].sort(key=lambda r: int(r["alpha"]))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
cmap = plt.get_cmap("tab10")

panels = [
    ("concept", "concept activation\n(насколько присутствует свойство)", "выше = сильнее эффект"),
    ("perplexity", "perplexity\n(ниже = связнее текст)", "выше = хуже связность"),
    ("repetition3", "repetition-rate (rep3)\n(доля повторных триграм)", "выше = зацикливание"),
]

for ax, (key, ylabel, subtitle) in zip(axes, panels):
    for i, (domain, rows) in enumerate(sorted(by_domain.items())):
        alphas = [int(r["alpha"]) for r in rows]
        vals = [float(r[key]) for r in rows]
        ax.plot(alphas, vals, "o-", color=cmap(i), label=domain)
    ax.set_xlabel("alpha (сила стиринга)")
    ax.set_ylabel(ylabel)
    ax.set_title(subtitle, fontsize=10)
    ax.set_xticks([0, 32, 128, 256])
    if key == "perplexity":
        ax.set_yscale("log")
axes[0].legend(fontsize=8)

fig.suptitle(
    "Plain steering: эффект растёт лишь до предела, дальше текст разрушается и целевое свойство пропадает вместе с ним\n"
    "(средняя панель: у quotations perplexity ПАДАЕТ при коллапсе — правая панель вскрывает это через rep3)",
    fontsize=10,
)
fig.tight_layout()
fig.savefig("plain_steering_sweep.png", dpi=130)
print("saved plain_steering_sweep.png")
