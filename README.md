# IterSolve

IterSolve — навчальна Python-бібліотека для дослідження систем лінійних алгебраїчних рівнянь $Ax=b$. Проєкт охоплює аналіз обумовленості матриць, збіжність ітераційних методів і порівняння розв’язувачів.

У поточній версії доступний [модуль обумовленості](docs/conditioning.md). Він обчислює число обумовленості й показує, як збурення матриці або правої частини змінюють розв’язок.

## Встановлення

Потрібен Python 3.10 або новіший. У корені репозиторію створи віртуальне середовище. Команди активації нижче для macOS і Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

VS Code може використовувати інтерпретатор `.venv/bin/python`. Для вибору відкрий **Python: Select Interpreter** у палітрі команд.

## Приклад

```python
from itersolve.conditioning import condition_number, hilbert_matrix

A = hilbert_matrix(5)
print(condition_number(A))
```

Демонстрація чутливості та локальні тести

```bash
python -m examples.conditioning_demo
python -m pytest
```

## Структура

| Папка | Вміст |
| --- | --- |
| `itersolve/` | Код бібліотеки та спільна перевірка вхідних даних |
| `tests/` | Автоматичні тести |
| `examples/` | Демонстрації роботи бібліотеки |
| `experiments/` | Скрипти для відтворення таблиць і графіків |
| `docs/` | Опис методів і результати експериментів |

Відкривайте pull request зі своєї гілки в `develop`. GitHub Actions запускає тести для pull request і для оновлень `develop` та `main`.
