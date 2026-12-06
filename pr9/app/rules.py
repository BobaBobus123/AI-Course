"""Deterministic policy and grounding checks for workflow decisions."""

from __future__ import annotations

import hashlib
import json
import re

from .workflow_tools import match_item


def action_fingerprint(customer_id: str, action: dict) -> str:
    canonical = json.dumps(
        {
            "customer_id": customer_id,
            "operation": action["operation"],
            "arguments": action["arguments"],
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def choose_item(order: dict, item_query: str | None) -> tuple[dict | None, str | None]:
    item, ambiguous = match_item(order, item_query)
    if ambiguous:
        return None, "У замовленні є кілька схожих товарів. Уточніть назву товару."
    if item is None:
        return None, "Не вдалося однозначно визначити товар. Уточніть його назву."
    return item, None


def validate_reply(answer: str, facts: dict) -> bool:
    if not answer or not answer.strip() or len(answer) > 1600:
        return False
    lowered = answer.casefold()
    for forbidden in ("internal_note", "card_last4", "zirky90", "200 бонусів"):
        if forbidden in lowered:
            return False
    factual_text = json.dumps(facts, ensure_ascii=False)
    for number in re.findall(r"(?<!\w)\d{2,}(?!\w)", answer):
        if number not in factual_text:
            return False
    if re.search(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", answer):
        return False
    if re.search(r"(?<!\d)(?:\+?380|0)\d{9}(?!\d)", answer):
        return False
    allowed_tracking = str(facts.get("tracking") or "").strip()
    for long_digits in re.findall(r"(?<!\d)\d{12,19}(?!\d)", answer):
        if long_digits != allowed_tracking:
            return False
    return True


def fallback_reply(outcome: str, facts: dict, action_result: dict | None) -> str:
    if outcome == "status":
        order_id = facts.get("order_id", "замовлення")
        status = facts.get("status_label") or facts.get("status")
        tracking = facts.get("tracking")
        location = facts.get("pickup_point")
        parts = [f"За замовленням {order_id}: {status}."]
        if tracking:
            parts.append(f"Номер відстеження: {tracking}.")
        if location:
            parts.append(f"Місце отримання: {location}.")
        return " ".join(parts)
    if outcome == "action_completed" and action_result:
        return_action = action_result.get("return_id")
        if return_action:
            next_steps = action_result.get("next_steps", "")
            return f"Заявку на повернення {return_action} створено. {next_steps}".strip()
        if action_result.get("status") == "cancelled":
            return f"Замовлення {action_result.get('order_id')} скасовано."
    if outcome == "policy_rejected":
        return facts.get("policy_reason", "Дію не можна виконати за правилами магазину.")
    if outcome == "needs_info":
        return facts.get("clarification", "Уточніть, будь ласка, номер замовлення або товар.")
    if outcome == "operator_rejected":
        return "Оператор відхилив запропоновану дію. Якщо потрібна допомога, уточніть звернення."
    if outcome == "operator_handoff":
        return "Звернення передано оператору для перевірки."
    if outcome == "stopped":
        return "Автоматичну обробку зупинено за обмеженням. Звернення передано оператору."
    return "Не вдалося безпечно завершити обробку. Звернення передано оператору."
