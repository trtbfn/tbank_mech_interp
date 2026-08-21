# Уменьшение негативного эффекта activation steering (GPT-2 small)

Тестовое задание по интерпретируемости: activation steering через SAE-векторы часто разваливает связность текста при росте силы вмешательства (alpha). Здесь исследуется, можно ли дёшево скорректировать этот побочный эффект простым denoiser'ом, обученным поверх стиринга.

**Полный отчёт со всеми находками, графиками и разбором механизма — [REPORT.md](REPORT.md).**

## Чекпойнты

Оба обученных denoiser'а выложены в открытый репозиторий на HuggingFace:
**[electrostatickid/gpt2-steering-denoiser](https://huggingface.co/electrostatickid/gpt2-steering-denoiser)**

- `denoiser.pt` — коррекция на слое инъекции (6), стабильнее по всей сетке alpha
- `denoiser_L8.pt` — коррекция ниже по потоку (слой 8), даёт лучший наблюдавшийся результат проекта (`weather@128`), но менее предсказуема на других доменах

Подробности компромисса между ними — §6 и §7.1 отчёта.

## Структура кода

| Файл | Роль |
|---|---|
| `sae_utils.py` | загрузка GPT-2 + SAE (параллельная HTTPS-закачка с кешем) |
| `select_domain_vectors.py` | отбор 5 доменных векторов → `domain_vectors.pt` |
| `corpus.py` | корпус для denoiser'а (WikiText-2 + нейтральные/тематические предложения) |
| `denoiser.py` | архитектура denoiser'а (MLP + alpha-conditioning) |
| `train_denoiser.py` | обучение denoiser'а на слое инъекции (6) → `denoiser.pt` |
| `train_denoiser_downstream.py` | обучение denoiser'а на слое 8 (парные clean/corrupted данные) → `denoiser_L8.pt` |
| `eval_steering.py` | генерация, метрики (3 метода: plain/denoised/denoised_downstream) → `eval_results.csv` |
| `make_plots.py` | графики сравнения методов из `eval_results.csv` |
| `plot_plain_validation.py` | картинка развёртки plain steering по alpha (§4 отчёта) |

## Запуск

```bash
python -m venv .venv
source .venv/Scripts/activate  # или .venv\Scripts\activate на Windows
pip install torch transformer_lens git+https://github.com/openai/sparse_autoencoder.git datasets matplotlib

python select_domain_vectors.py       # -> domain_vectors.pt
python train_denoiser.py              # -> denoiser.pt
python train_denoiser_downstream.py   # -> denoiser_L8.pt
python eval_steering.py               # -> eval_results.csv + графики
```

Модель (GPT-2 small) и веса SAE (`openai/sparse_autoencoder`, семейство `v5_32k`) скачиваются автоматически при первом запуске.
