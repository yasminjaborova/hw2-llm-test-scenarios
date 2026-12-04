#!/usr/bin/env python3
"""Генерация тестовых сценариев для формы регистрации с помощью LLM через Ollama.

Пример:
    python generate_scenarios.py 5
    python generate_scenarios.py 8 --model llama3.1:8b --output scenarios.md
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import ollama


DEFAULT_MODEL = "qwen2.5:7b"
DEFAULT_OUTPUT = "test_scenarios.md"
MAX_ATTEMPTS = 3

FORM_DESCRIPTION = """Форма регистрации пользователя содержит:
1. Поле «Имя пользователя» (текстовое поле).
2. Поле «Пароль» (скрытый ввод).
3. Поле «Подтверждение пароля» (скрытый ввод).
4. Кнопка «Зарегистрировать»."""

# JSON-схема ответа: Ollama ограничивает генерацию этой структурой (structured outputs).
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "scenarios": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "type": {"type": "string", "enum": ["positive", "negative"]},
                    "priority": {"type": "string", "enum": ["High", "Medium", "Low"]},
                    "preconditions": {"type": "string"},
                    "test_data": {
                        "type": "object",
                        "properties": {
                            "username": {"type": "string"},
                            "password": {"type": "string"},
                            "password_confirmation": {"type": "string"},
                        },
                        "required": ["username", "password", "password_confirmation"],
                    },
                    "steps": {"type": "array", "items": {"type": "string"}},
                    "expected_result": {"type": "string"},
                },
                "required": [
                    "title",
                    "type",
                    "priority",
                    "preconditions",
                    "test_data",
                    "steps",
                    "expected_result",
                ],
            },
        }
    },
    "required": ["scenarios"],
}


def positive_count(total: int) -> tuple[int, int]:
    """Делит сценарии на позитивные и негативные: оба типа присутствуют всегда."""
    positive = max(1, total // 2)
    return positive, total - positive


def build_prompt(total: int) -> str:
    positive, negative = positive_count(total)
    return f"""Ты — опытный QA-инженер. Составь тестовые сценарии для формы регистрации.

{FORM_DESCRIPTION}

Требования:
- Ровно {total} сценариев: {positive} позитивных (type = "positive") и {negative} негативных (type = "negative").
- Сценарии не должны повторять друг друга: каждый проверяет свою идею.
- Негативные сценарии покрывают разные ошибки: пустые поля, несовпадение паролей,
  слишком короткий/слабый пароль, недопустимые символы в имени, уже занятое имя и т. п.
- В test_data укажи конкретные значения полей (пустое поле — пустая строка "").
- steps — короткие действия пользователя по порядку, без нумерации.
- expected_result — конкретный наблюдаемый результат (сообщение, переход, состояние кнопки).
- Весь текст — на русском языке.

Верни только JSON по заданной схеме."""


def request_scenarios(model: str, total: int, temperature: float) -> list[dict]:
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": build_prompt(total)}],
        format=RESPONSE_SCHEMA,
        options={"temperature": temperature},
    )
    return json.loads(response["message"]["content"])["scenarios"]


def validate(scenarios: list[dict], total: int) -> str | None:
    """Возвращает текст проблемы или None, если ответ подходит."""
    if len(scenarios) != total:
        return f"ожидалось {total} сценариев, получено {len(scenarios)}"
    types = {s["type"] for s in scenarios}
    if types != {"positive", "negative"}:
        return f"нужны и позитивные, и негативные сценарии, получено: {sorted(types)}"
    return None


def generate(model: str, total: int, temperature: float) -> list[dict]:
    problem = "нет ответа"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            scenarios = request_scenarios(model, total, temperature)
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            problem = f"некорректный ответ модели: {error}"
        else:
            problem = validate(scenarios, total)
            if problem is None:
                # Сначала позитивные, затем негативные — так удобнее читать.
                return sorted(scenarios, key=lambda s: s["type"] != "positive")
        print(f"Попытка {attempt}/{MAX_ATTEMPTS}: {problem}", file=sys.stderr)
    raise RuntimeError(f"Не удалось получить корректные сценарии: {problem}")


def show(value: str) -> str:
    return f"`{value}`" if value else "_(пусто)_"


def to_markdown(scenarios: list[dict], model: str) -> str:
    positive = sum(s["type"] == "positive" for s in scenarios)
    lines = [
        "# Тестовые сценарии: форма регистрации пользователя",
        "",
        f"- Модель: `{model}`",
        f"- Дата генерации: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Всего сценариев: {len(scenarios)} "
        f"(позитивных: {positive}, негативных: {len(scenarios) - positive})",
        "",
        "## Объект тестирования",
        "",
        FORM_DESCRIPTION,
        "",
        "## Сводка",
        "",
        "| ID | Сценарий | Тип | Приоритет |",
        "|---|---|---|---|",
    ]
    for number, s in enumerate(scenarios, start=1):
        kind = "Позитивный" if s["type"] == "positive" else "Негативный"
        lines.append(f"| TC-{number:02d} | {s['title']} | {kind} | {s['priority']} |")

    for number, s in enumerate(scenarios, start=1):
        kind = "Позитивный" if s["type"] == "positive" else "Негативный"
        data = s["test_data"]
        lines += [
            "",
            f"## TC-{number:02d}. {s['title']}",
            "",
            f"**Тип:** {kind}  ",
            f"**Приоритет:** {s['priority']}  ",
            f"**Предусловия:** {s['preconditions']}",
            "",
            "**Тестовые данные:**",
            "",
            "| Поле | Значение |",
            "|---|---|",
            f"| Имя пользователя | {show(data['username'])} |",
            f"| Пароль | {show(data['password'])} |",
            f"| Подтверждение пароля | {show(data['password_confirmation'])} |",
            "",
            "**Шаги:**",
            "",
        ]
        lines += [f"{step_no}. {step}" for step_no, step in enumerate(s["steps"], start=1)]
        lines += ["", f"**Ожидаемый результат:** {s['expected_result']}"]
    return "\n".join(lines) + "\n"


def scenario_count(value: str) -> int:
    number = int(value)
    if number < 2:
        raise argparse.ArgumentTypeError("нужно минимум 2 сценария: позитивный и негативный")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Генерация позитивных и негативных тестовых сценариев "
        "для формы регистрации с помощью Ollama."
    )
    parser.add_argument("count", type=scenario_count, help="количество сценариев (от 2)")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"модель Ollama (по умолчанию {DEFAULT_MODEL})")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help=f"файл Markdown (по умолчанию {DEFAULT_OUTPUT})")
    parser.add_argument("-t", "--temperature", type=float, default=0.7, help="температура генерации (по умолчанию 0.7)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(f"Генерирую {args.count} сценариев моделью {args.model}...")
    try:
        scenarios = generate(args.model, args.count, args.temperature)
    except ollama.ResponseError as error:
        print(f"Ошибка Ollama: {error.error}. Скачайте модель: ollama pull {args.model}", file=sys.stderr)
        return 1
    except ConnectionError:
        print("Ollama не запущена. Запустите: ollama serve", file=sys.stderr)
        return 1
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1

    Path(args.output).write_text(to_markdown(scenarios, args.model), encoding="utf-8")
    print(f"Готово: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
