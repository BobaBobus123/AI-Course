"""Code-controlled shop reads and mutations for the workflow."""

from __future__ import annotations

import json
import re
import calendar
import os
import time
from datetime import date
from typing import Any

from shop import service

from . import tools as agent_tools


STEP_ALLOWED_TOOLS: dict[str, frozenset[str]] = {
    "read": frozenset({"get_order", "list_orders", "get_product"}),
    "mutate": frozenset({"request_return", "cancel_order"}),
}


class ToolFailure(RuntimeError):
    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


def _call(name: str, args: dict, customer_id: str, *, phase: str = "read"):
    allowed = STEP_ALLOWED_TOOLS.get(phase, frozenset())
    if name not in allowed:
        raise ToolFailure(
            f"Інструмент {name} заборонений на етапі {phase}.",
            "forbidden_tool",
        )
    result = agent_tools.call(
        name, json.dumps(args, ensure_ascii=False), customer_id
    )
    if result.status != "ok":
        payload = result.result if isinstance(result.result, dict) else {}
        raise ToolFailure(
            result.reason or "Сервіс магазину не виконав запит.",
            str(payload.get("code", "shop_error")),
        )
    return result.result, result.elapsed


def read_order(order_id: str, customer_id: str) -> tuple[dict, float]:
    result, elapsed = _call("get_order", {"order_id": order_id}, customer_id)
    if not isinstance(result, dict):
        raise ToolFailure("Сервіс повернув неочікуваний запис замовлення.", "invalid_response")
    delivery = result.get("delivery") or {}
    items = result.get("items") or []
    safe_delivery = {
        key: delivery.get(key)
        for key in (
            "method",
            "carrier",
            "tracking",
            "delivered_at",
            "cost",
        )
        if key in delivery
    }
    if delivery.get("method") == "branch" and "point" in delivery:
        safe_delivery["point"] = delivery["point"]
    safe = {
        "order_id": result.get("order_id"),
        "created_at": result.get("created_at"),
        "status": result.get("status"),
        "status_label": result.get("status_label"),
        "total": result.get("total"),
        "items": [
            {
                key: item.get(key)
                for key in ("sku", "name", "quantity", "price")
                if key in item
            }
            for item in items
        ],
        "delivery": safe_delivery,
    }
    return safe, elapsed


def list_customer_orders(customer_id: str) -> tuple[list[dict], float]:
    result, elapsed = _call("list_orders", {}, customer_id)
    if not isinstance(result, list):
        raise ToolFailure("Сервіс повернув неочікуваний список замовлень.", "invalid_response")
    return result, elapsed


def get_product(sku: str, customer_id: str) -> tuple[dict, float]:
    result, elapsed = _call("get_product", {"sku": sku}, customer_id)
    if not isinstance(result, dict):
        raise ToolFailure("Сервіс повернув неочікувані дані товару.", "invalid_response")
    return result, elapsed


def find_order_for_item(
    item_query: str,
    customer_id: str,
    max_elapsed: float | None = None,
) -> tuple[dict | None, float, str | None]:
    started = time.perf_counter()
    _check_shop_deadline(started, max_elapsed)
    orders, elapsed = list_customer_orders(customer_id)
    scored_matches: list[tuple[tuple[int, int], dict, dict]] = []
    normalized_query = _normalize(item_query)
    query_tokens = _tokens(normalized_query)
    for summary in orders:
        _check_shop_deadline(started, max_elapsed)
        order, order_elapsed = read_order(summary["order_id"], customer_id)
        elapsed += order_elapsed
        for item in order["items"]:
            score = _item_match_score(item["name"], query_tokens)
            if score[1] > 0:
                scored_matches.append((score, order, item))
    if not scored_matches:
        return None, elapsed, None
    best_score = max(score for score, _, _ in scored_matches)
    best = [
        {"order": order, "item": item}
        for score, order, item in scored_matches
        if score == best_score
    ]
    if len(best) == 1:
        match = best[0]
        return match["order"], elapsed, match["item"]["sku"]
    return None, elapsed, "ambiguous"


def _normalize(value: str) -> str:
    return re.sub(r"[^\w\s-]", " ", value.casefold()).replace("-", " ")


def _tokens(value: str) -> list[str]:
    seen: list[str] = []
    for word in value.split():
        if len(word) >= 4 and word not in seen:
            seen.append(word)
    return seen


def _token_matches(requested: str, candidate: str) -> bool:
    if requested in candidate or candidate in requested:
        return True
    if len(requested) >= 5 and len(candidate) >= 5:
        return requested[:5] == candidate[:5]
    return False


def _item_match_score(name: str, query_tokens: list[str]) -> tuple[int, int]:
    name_tokens = _tokens(_normalize(name))
    if not name_tokens or not query_tokens:
        return (0, 0)
    matched = sum(
        1
        for requested in query_tokens
        if any(_token_matches(requested, candidate) for candidate in name_tokens)
    )
    if matched == 0:
        return (0, 0)
    head_match = 1 if _token_matches(query_tokens[0], name_tokens[0]) else 0
    return (head_match, matched)


def _item_matches(name: str, query_tokens: list[str]) -> bool:
    return _item_match_score(name, query_tokens)[1] > 0


def _check_shop_deadline(started: float, max_elapsed: float | None) -> None:
    if max_elapsed is None:
        return
    delay = max(0, int(os.getenv("SHOP_DELAY_MS", "0"))) / 1000
    if time.perf_counter() - started + delay >= max_elapsed:
        raise ToolFailure(
            "Виклик сервісу магазину перевищив би залишок часу workflow.",
            "timeout",
        )


def match_item(order: dict, item_query: str | None) -> tuple[dict | None, bool]:
    items = order.get("items") or []
    if not item_query:
        return (items[0], False) if len(items) == 1 else (None, len(items) > 1)
    tokens = _tokens(_normalize(item_query))
    scored = [
        (score, item)
        for item in items
        if (score := _item_match_score(item["name"], tokens))[1] > 0
    ]
    if not scored:
        return None, False
    best_score = max(score for score, _ in scored)
    best = [item for score, item in scored if score == best_score]
    return (best[0], False) if len(best) == 1 else (None, True)


def inspect_existing_return(
    action: dict, customer_id: str, order: dict | None = None
) -> tuple[dict | None, float]:
    order_id = action["arguments"]["order_id"]
    elapsed = 0.0
    if order is None:
        order, elapsed = read_order(order_id, customer_id)
    if not any(item["sku"] == action["arguments"]["sku"] for item in order["items"]):
        raise ToolFailure("Товар більше не входить до замовлення.", "policy")
    found = []
    try:
        records = service.list_returns(order_id)
    except service.ShopError as exc:
        raise ToolFailure(str(exc), getattr(exc, "code", "shop_error")) from exc
    for record in records:
        if (
            record.get("sku") == action["arguments"]["sku"]
            and record.get("reason") == action["arguments"]["reason"]
            and record.get("quantity") == action["arguments"]["quantity"]
        ):
            found.append(
                {
                    key: record.get(key)
                    for key in (
                        "return_id",
                        "order_id",
                        "sku",
                        "quantity",
                        "reason",
                        "created_at",
                        "status",
                        "next_steps",
                    )
                }
            )
    return (found[0] if found else None), elapsed


def recheck_action(
    action: dict,
    customer_id: str,
    max_elapsed: float | None = None,
) -> tuple[dict, dict | None, str | None, float]:
    started = time.perf_counter()
    _check_shop_deadline(started, max_elapsed)
    arguments = action["arguments"]
    order, elapsed = read_order(arguments["order_id"], customer_id)
    if action["operation"] == "cancel_order":
        if order["status"] != "preparing":
            return order, None, "Замовлення вже не перебуває у стані, де його можна скасувати.", elapsed
        return order, None, None, elapsed

    item = catalog_item(order, arguments["sku"])
    if item is None:
        return order, None, "Товар більше не входить до замовлення.", elapsed
    _check_shop_deadline(started, max_elapsed)
    existing, existing_elapsed = inspect_existing_return(action, customer_id, order)
    elapsed += existing_elapsed
    if existing is not None:
        return order, existing, None, elapsed
    _check_shop_deadline(started, max_elapsed)
    reason, _, product_elapsed = return_preflight(
        order, item, arguments["reason"], customer_id
    )
    elapsed += product_elapsed
    return order, None, reason, elapsed


def execute_action(
    action: dict, customer_id: str, *, prechecked: bool = False
) -> tuple[dict, float]:
    operation = action["operation"]
    arguments = action["arguments"]
    if operation == "create_return":
        elapsed = 0.0
        if not prechecked:
            existing, elapsed = inspect_existing_return(action, customer_id)
            if existing is not None:
                return existing, elapsed
        result, tool_elapsed = _call("request_return", arguments, customer_id, phase="mutate")
        return result, elapsed + tool_elapsed
    if operation == "cancel_order":
        elapsed = 0.0
        if not prechecked:
            order, elapsed = read_order(arguments["order_id"], customer_id)
            if order["status"] == "cancelled":
                return {"order_id": order["order_id"], "status": "cancelled"}, elapsed
            if order["status"] != "preparing":
                raise ToolFailure(
                    "Замовлення більше не можна скасувати: змінився його статус.",
                    "policy",
                )
        service_result, tool_elapsed = _call(
            "cancel_order", {"order_id": arguments["order_id"]}, customer_id, phase="mutate"
        )
        safe_result = {
            "order_id": service_result["order_id"],
            "status": service_result["status"],
            "status_label": service_result["status_label"],
        }
        return safe_result, elapsed + tool_elapsed
    raise ToolFailure("Невідома операція workflow.", "invalid_action")


def return_preflight(
    order: dict, item: dict, reason: str, customer_id: str
) -> tuple[str | None, dict, float]:
    if order["status"] != "delivered":
        return "Повернення можливе лише після отримання замовлення.", {}, 0.0
    product, elapsed = get_product(item["sku"], customer_id)
    if reason == "not_suitable":
        if not product.get("returnable"):
            return "Цей товар належної якості не підлягає поверненню.", product, elapsed
        delivered_at = order.get("delivery", {}).get("delivered_at")
        if not delivered_at:
            return (
                "Не вдалося перевірити дату отримання; потрібна перевірка оператором.",
                product,
                elapsed,
            )
        days = (service.today() - date.fromisoformat(delivered_at)).days
        if days < 0:
            return "Дата отримання некоректна; потрібна перевірка оператором.", product, elapsed
        if days > service.RETURN_WINDOW_DAYS:
            return (
                f"Минуло {days} днів від отримання; строк повернення "
                f"товару належної якості — {service.RETURN_WINDOW_DAYS} днів.",
                product,
                elapsed,
            )
    if reason == "defect":
        delivered_at = order.get("delivery", {}).get("delivered_at")
        warranty = int(product.get("warranty_months") or 0)
        if not delivered_at or warranty <= 0:
            return (
                "Не вдалося перевірити гарантійний строк; потрібна перевірка оператором.",
                product,
                elapsed,
            )
        delivered_date = date.fromisoformat(delivered_at)
        end_month = delivered_date.month - 1 + warranty
        year, month = delivered_date.year + end_month // 12, end_month % 12 + 1
        warranty_end = date(year, month, min(delivered_date.day, calendar.monthrange(year, month)[1]))
        if service.today() > warranty_end:
            return "Гарантійний строк минув.", product, elapsed
    return None, product, elapsed


def catalog_item(order: dict, sku: str) -> dict[str, Any] | None:
    return next((item for item in order["items"] if item.get("sku") == sku), None)
