# GPT-2 для генерации футбольных комментариев

Дообучение **GPT-2 Medium (355M)** на корпусе текстовых комментариев футбольных
матчей: модель продолжает любой промпт в стиле реальной ленты событий -
«Attempt missed…», «Foul by…», «Goal! …», «Substitution…». Качество измерено
**Perplexity** и **MOS** и сопоставлено с базовой моделью.

## Результаты

| Метрика | Базовая GPT-2 Medium | Дообученная |
|:---|---:|---:|
| Perplexity (val), ниже-лучше | 6.41 | **1.57** |
| BLEU, выше-лучше | 0.0187 | **0.6323** |
| Средняя длина генерации, слов | 65.2 | 44.4 |
| MOS (1..5), выше-лучше | 2.91 | **4.48** |

Perplexity снизилась на 75.6%, BLEU вырос примерно в 34 раза, MOS (слепая
оценка) поднялся с 2.91 до 4.48. Подробный разбор - в [REPORT.md](REPORT.md).

## Наглядный пример

Один и тот же промпт **«In the second half»**:

- **Базовая GPT-2** теряет контекст и уходит в новости: *«…of November 2013, the
  Israeli authorities announced they would launch a full and thorough
  investigation…»*
- **Дообученная** продолжает как ленту матча: *«…Jonathan Viera tries a through
  ball, but Victor Ruiz is caught offside. Foul by Jonathan Viera (Las Palmas).
  Manu Trigueros (Villarreal) wins a free kick…»*

Больше пар (base vs дообученная) - в
[results/generations/comparison_extra.txt](results/generations/comparison_extra.txt).

## О задаче

Дано: корпус текстовых описаний моментов из датасета **Football Events** -
941 009 событий из 9074 матчей топ-5 европейских лиг за сезоны 2011-2017,
комментарии собраны с BBC, ESPN и OneFootball. Нужно построить языковую модель,
которая порождает связные описания матчей, и честно оценить ее качество.

Тип задачи - causal (авторегрессионное) языковое моделирование; подход -
fine-tuning предобученной GPT-2 Medium.

## Подход

1. **Сборка корпуса по матчам.** События группируются по матчу, сортируются по
   хронологии, сверху добавляется заголовок «команда vs соперник», в конце -
   токен `<|endoftext|>` как граница матча.
2. **Очистка кодировки.** В именах игроков и команд был тройной mojibake;
   восстановили UTF-8 и унифицировали в латинскую транслитерацию.
3. **Токенизация и нарезка.** Тексты склеиваются в общий поток токенов и режутся
   на блоки по 256 (матчи доходят до 2244 токенов и превышают контекст GPT-2).
4. **Разбиение по матчам** (80/20) с проверкой на утечку - пересечение матчей
   train/val равно нулю.
5. **Дообучение** GPT-2 Medium (Causal LM) с ранней остановкой по `eval_loss`.
6. **Оценка**: Perplexity, BLEU, MOS, плюс сравнение конфигураций декодирования.

## Гиперпараметры обучения

GPT-2 Medium (24 слоя, n_embd 1024, 16 голов, контекст 1024); batch 8 ×
gradient_accumulation 4 (эффективный батч 32), learning_rate 5e-5, warmup 200,
weight_decay 0.01, fp16, потолок 3 эпохи + ранняя остановка (patience 1), seed 42.
Прошли все 3 эпохи (val-loss 0.511 → 0.461 → 0.449), ~7.5 ч на одном GPU Tesla T4.

## Сравнение конфигураций декодирования

При одних и тех же весах параметры декодирования задают характер текста:

| Конфигурация | avg_length | repetition_ratio | football_term_coverage |
|:---|---:|---:|---:|
| `greedy` | 43.2 | 0.305 | 1.00 |
| `beam_4` | 37.0 | 0.230 | 0.80 |
| `t0.9_p0.95_rp1.1` | 49.4 | 0.000 | 1.00 |
| `t1.2_p0.98` | 44.4 | 0.037 | 1.00 |
| `t0.7_p0.9_rp1.3` | 22.4 | 0.000 | 1.00 |

`repetition_penalty` ≥ 1.1 полностью убирает повторы; greedy и beam повторяются
сильнее всего.

## Структура репозитория

```
.
├── README.md
├── REPORT.md                                  - отчет с таблицами и выводами
├── requirements.txt
├── notebooks/
│   └── 01_training_and_evaluation.ipynb       - весь пайплайн с выводами прогона
└── results/
    ├── tables/        - metrics, styles_comparison, mos_results (csv + md)
    ├── generations/   - примеры генерации (base vs дообученная, стили)
    └── mos/           - анкета, ключ, оценки MOS
```

## Данные и модель

Большие файлы в репозиторий не входят (лимит GitHub 100 МБ/файл):

- **Датасет:** [Football Events на Kaggle](https://www.kaggle.com/datasets/secareanualin/football-events).
  В проекте используется очищенная версия `events_cleaned.csv` (колонки
  `id_odsp, sort_order, text, event_team, opponent`, удалены пустые `text`).
- **Дообученная модель:** [Mook21/gpt2-medium-football-commentary](https://huggingface.co/Mook21/gpt2-medium-football-commentary)
  на Hugging Face Hub.

Быстрая загрузка модели:

```python
from transformers import GPT2LMHeadModel, GPT2Tokenizer

repo = "Mook21/gpt2-medium-football-commentary"
tok = GPT2Tokenizer.from_pretrained(repo)
model = GPT2LMHeadModel.from_pretrained(repo)

inputs = tok("In the 90th minute", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=80, do_sample=True,
                     temperature=0.9, top_p=0.95, top_k=50,
                     pad_token_id=tok.eos_token_id)
print(tok.decode(out[0], skip_special_tokens=True))
```

## Воспроизведение (Kaggle)

Ноутбук самодостаточен и рассчитан на Kaggle.

1. В Settings включить **GPU (T4)** и **Internet** (для скачивания `gpt2-medium`).
2. В Add Input подключить датасет с файлом `events_cleaned.csv`.
3. Открыть `notebooks/01_training_and_evaluation.ipynb` и выполнить Run All.
   Для быстрой проверки пайплайна - `max_steps=50` в ячейке обучения.

Ноутбук версионно-устойчив: имена аргументов `Trainer`
(`eval_strategy`/`evaluation_strategy`, `processing_class`/`tokenizer`)
выбираются по сигнатуре, поэтому он работает и на `transformers` 4.40+, и на 5.x.

## Стек

Python 3.12, PyTorch 2.10 (CUDA), Transformers 5.0, Datasets 4.8, NLTK 3.9.
Обучение и оценка - Kaggle (GPU Tesla T4).

---

## Author

**Oleg Sadykhov** - M.Sc. student, Faculty of AI Technologies (AI in Industry track), ITMO University, Saint Petersburg, Russia
[ovelsad23@gmail.com](mailto:ovelsad23@gmail.com) · [github.com/ovelsad](https://github.com/ovelsad)
