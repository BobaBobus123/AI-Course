"""Code-directed customer-service workflow with persistent operator pauses."""

from __future__ import annotations

import json
import os
import time
from copy import deepcopy
from typing import Any

from . import rules, tools as agent_tools, workflow_model, workflow_tools
from .state import add_step, new_state
from .store import (
    DuplicateDecision,
    Store,
    StoreError,
)


MAX_STEPS = int(os.getenv("WORKFLOW_MAX_STEPS", "15"))
TIMEOUT_SECONDS = float(os.getenv("WORKFLOW_TIMEOUT", "60"))
TOKEN_BUDGET = int(os.getenv("WORKFLOW_TOKEN_BUDGET", "8000"))

if MAX_STEPS < 1 or TIMEOUT_SECONDS <= 0 or TOKEN_BUDGET < 1:
    raise ValueError("Workflow step, time, and token limits must be positive.")

_default_store: Store | None = None


class LimitReached(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class Budget:
    def __init__(self, state: dict):
        self.last = time.perf_counter()
        self.base_elapsed = float(state["limits"]["elapsed_seconds"])

    def elapsed_since_checkpoint(self) -> float:
        return max(0.0, time.perf_counter() - self.last)

    def remaining_seconds(self, state: dict) -> float:
        return TIMEOUT_SECONDS - float(state["limits"]["elapsed_seconds"]) - self.elapsed_since_checkpoint()

    def check(
        self,
        state: dict,
        *,
        model_call: bool = False,
        reserve_tokens: int = 0,
    ) -> None:
        if state["limits"]["step_count"] >= MAX_STEPS:
            raise LimitReached("step_limit", "Вичерпано дозволену кількість кроків.")
        if self.remaining_seconds(state) <= 0:
            raise LimitReached("timeout", "Вичерпано час автоматичної обробки.")
        if model_call and state["limits"]["tokens_used"] + reserve_tokens > TOKEN_BUDGET:
            raise LimitReached("token_budget", "Вичерпано бюджет токенів звернення.")

    def reserve(
        self,
        state: dict,
        *,
        steps: int,
        tokens: int = 0,
        seconds: float = 0.0,
    ) -> None:
        if state["limits"]["step_count"] + steps > MAX_STEPS:
            raise LimitReached("step_limit", "Не вистачає кроків для безпечного завершення.")
        if self.remaining_seconds(state) <= seconds:
            raise LimitReached("timeout", "Не вистачає часу для безпечного завершення.")
        if state["limits"]["tokens_used"] + tokens > TOKEN_BUDGET:
            raise LimitReached("token_budget", "Не вистачає токенів для безпечного завершення.")

    def checkpoint(self) -> None:
        self.last = time.perf_counter()


def _persist(store: Store, state: dict) -> dict:
    saved = store.mutate(
        state["id"],
        lambda current: current.update(deepcopy(state)),
    )
    state.clear()
    state.update(saved)
    return state


def _record(
    store: Store,
    state: dict,
    budget: Budget,
    *,
    kind: str,
    name: str,
    status: str,
    received: object = None,
    returned: object = None,
    elapsed: float = 0.0,
) -> None:
    if kind not in {"model", "tool"}:
        budget.check(state)
    add_step(
        state,
        kind=kind,
        name=name,
        status=status,
        received=received,
        returned=returned,
        elapsed=elapsed,
    )
    _persist(store, state)
    budget.checkpoint()


def _model_usage(state: dict, meta: dict) -> None:
    limits = state["limits"]
    limits["tokens_used"] += int(meta.get("total_tokens", 0))
    limits["tokens_estimated"] = (
        limits["tokens_estimated"] or bool(meta.get("estimated"))
    )
    limits["model_calls"] += int(meta.get("calls", 1))
    limits["model"] = meta.get("model") or limits["model"]


def _set_status(
    store: Store,
    state: dict,
    status: str,
    *,
    error: dict | None = None,
) -> None:
    state["status"] = status
    state["error"] = error
    _persist(store, state)


def _fallback(state: dict, outcome: str) -> str:
    return rules.fallback_reply(outcome, state["facts"], state["action_result"])


def _finish(
    store: Store,
    state: dict,
    budget: Budget,
    *,
    outcome: str,
    terminal_status: str,
) -> dict:
    state["outcome"] = outcome
    answer_status = "ok"
    answer_meta: dict[str, Any] = {}
    answer = ""
    try:
        budget.check(
            state,
            model_call=True,
            reserve_tokens=workflow_model.reply_token_reservation(
                state["request_text"], state["facts"], outcome
            ),
        )
        started = time.perf_counter()
        answer, answer_meta = workflow_model.write_reply(
            state["request_text"],
            state["facts"],
            outcome,
            timeout=budget.remaining_seconds(state),
        )
        answer_elapsed = float(
            answer_meta.get("elapsed_seconds", time.perf_counter() - started)
        )
        _model_usage(state, answer_meta)
        valid = rules.validate_reply(answer, state["facts"])
        if state["limits"]["tokens_used"] > TOKEN_BUDGET:
            valid = False
            terminal_status = "stopped"
            state["error"] = {
                "code": "token_budget",
                "message": "Фактична кількість токенів перевищила бюджет звернення.",
            }
        if not valid:
            answer_status = "grounding_rejected"
            answer = _fallback(state, outcome)
        _record(
            store,
            state,
            budget,
            kind="model",
            name="customer_reply",
            status=answer_status,
            received={"facts": state["facts"], "outcome": outcome},
            returned=answer if valid else {"fallback": answer},
            elapsed=answer_elapsed,
        )
        _record(
            store,
            state,
            budget,
            kind="code",
            name="reply_grounding_check",
            status="passed" if valid else "replaced_with_safe_fallback",
            received={"answer": answer if valid else "[discarded]"},
            returned={"accepted": valid},
        )
    except LimitReached as exc:
        answer = _fallback(state, "stopped")
        terminal_status = "stopped"
        state["error"] = {"code": exc.code, "message": str(exc)}
    except workflow_model.ModelError as exc:
        answer = _fallback(state, outcome)
        terminal_status = "failed"
        state["error"] = {"code": exc.code, "message": str(exc)}
        try:
            _record(
                store,
                state,
                budget,
                kind="model",
                name="customer_reply",
                status="failed",
                received={"outcome": outcome},
                returned={"code": exc.code},
            )
        except LimitReached:
            pass

    state["answer"] = answer
    state["status"] = terminal_status
    _persist(store, state)
    return state


def _stop(
    store: Store,
    state: dict,
    budget: Budget,
    exc: LimitReached,
) -> dict:
    state["error"] = {"code": exc.code, "message": str(exc)}
    state["facts"]["stop_reason"] = str(exc)
    return _finish(
        store,
        state,
        budget,
        outcome="stopped",
        terminal_status="stopped",
    )


def _shop_step(
    store: Store,
    state: dict,
    budget: Budget,
    name: str,
    received: object,
    operation,
) -> Any:
    budget.check(state)
    delay = max(0, int(agent_tools.SHOP_DELAY_MS))
    if delay / 1000 >= budget.remaining_seconds(state):
        raise LimitReached(
            "timeout", "Виклик сервісу магазину перевищив би залишок часу workflow."
        )
    started = time.perf_counter()
    try:
        result, elapsed = operation()
    except workflow_tools.ToolFailure as exc:
        elapsed = time.perf_counter() - started
        _record(
            store,
            state,
            budget,
            kind="tool",
            name=name,
            status="error",
            received=received,
            returned={"code": exc.code, "message": str(exc)},
            elapsed=elapsed,
        )
        raise
    _record(
        store,
        state,
        budget,
        kind="tool",
        name=name,
        status="ok",
        received=received,
        returned=result,
        elapsed=elapsed,
    )
    return result


def _lookup_order(
    store: Store,
    state: dict,
    budget: Budget,
    intent: dict,
) -> tuple[dict | None, str | None, str | None]:
    if intent.get("order_id"):
        result = _shop_step(
            store,
            state,
            budget,
            "get_order",
            {"order_id": intent["order_id"]},
            lambda: workflow_tools.read_order(
                intent["order_id"], state["customer_id"]
            ),
        )
        return result, None, None
    if not intent.get("item_query"):
        return None, "Уточніть номер замовлення або назву товару.", None
    budget.check(state)
    started = time.perf_counter()
    try:
        order, elapsed, sku_or_reason = workflow_tools.find_order_for_item(
            intent["item_query"],
            state["customer_id"],
            max_elapsed=budget.remaining_seconds(state),
        )
    except workflow_tools.ToolFailure as exc:
        if exc.code == "timeout":
            raise LimitReached("timeout", str(exc)) from exc
        elapsed = time.perf_counter() - started
        _record(
            store,
            state,
            budget,
            kind="tool",
            name="find_order_by_item",
            status="error",
            received={"item_query": intent["item_query"]},
            returned={"code": exc.code, "message": str(exc)},
            elapsed=elapsed,
        )
        raise
    safe_result = {
        "order_id": order.get("order_id") if order else None,
        "sku": sku_or_reason if order and sku_or_reason not in {"ambiguous"} else None,
        "matches": "ambiguous" if sku_or_reason == "ambiguous" else bool(order),
    }
    _record(
        store,
        state,
        budget,
        kind="tool",
        name="find_order_by_item",
        status="ok",
        received={"item_query": intent["item_query"]},
        returned=safe_result,
        elapsed=elapsed,
    )
    if sku_or_reason == "ambiguous":
        return None, "Знайдено кілька відповідних товарів. Уточніть замовлення.", None
    return order, None if order else "Не знайшов відповідне замовлення. Уточніть його номер.", sku_or_reason


def _needs_info(
    store: Store,
    state: dict,
    budget: Budget,
    message: str,
) -> dict:
    state["facts"]["clarification"] = message
    return _finish(
        store,
        state,
        budget,
        outcome="needs_info",
        terminal_status="needs_info",
    )


def _handle_intent(
    store: Store, state: dict, budget: Budget, intent: dict
) -> dict:
    if intent["multiple_actions"]:
        state["facts"]["handoff_reason"] = "У зверненні одночасно запитано кілька дій."
        return _finish(
            store, state, budget, outcome="operator_handoff", terminal_status="handed_off"
        )
    if intent["intent"] == "unknown":
        return _needs_info(
            store, state, budget, "Не зрозумів намір. Уточніть, будь ласка, звернення."
        )
    if intent["intent"] == "other":
        state["facts"]["handoff_reason"] = "Звернення не належить до трьох підтриманих типів."
        return _finish(
            store, state, budget, outcome="operator_handoff", terminal_status="handed_off"
        )

    order, clarification, matched_sku = _lookup_order(
        store, state, budget, intent
    )
    if clarification:
        return _needs_info(store, state, budget, clarification)
    if order is None:
        return _needs_info(
            store, state, budget, "Замовлення не знайдено або воно недоступне."
        )
    state["order_id"] = order["order_id"]
    state["facts"].update(
        {
            "order_id": order["order_id"],
            "status": order["status"],
            "status_label": order["status_label"],
        }
    )
    route = intent["intent"]
    if route == "status":
        delivery = order.get("delivery") or {}
        state["facts"].update(
            {
                "tracking": delivery.get("tracking"),
                "pickup_point": (
                    delivery.get("point")
                    if delivery.get("method") == "branch"
                    and order["status"] == "at_pickup_point"
                    else None
                ),
            }
        )
        _record(
            store,
            state,
            budget,
            kind="code",
            name="route_status",
            status="passed",
            received={"intent": route, "order_id": order["order_id"]},
            returned={"status": order["status"]},
        )
        return _finish(
            store, state, budget, outcome="status", terminal_status="completed"
        )

    if route == "cancel":
        _record(
            store,
            state,
            budget,
            kind="code",
            name="check_cancellation_policy",
            status="passed" if order["status"] == "preparing" else "rejected",
            received={"status": order["status"]},
            returned={"allowed": order["status"] == "preparing"},
        )
        if order["status"] != "preparing":
            state["facts"]["policy_reason"] = (
                "Скасувати можна лише замовлення, яке ще готується."
            )
            return _finish(
                store,
                state,
                budget,
                outcome="policy_rejected",
                terminal_status="completed",
            )
        action = {
            "operation": "cancel_order",
            "arguments": {"order_id": order["order_id"]},
            "justification": "Замовлення ще готується; скасування дозволене правилами.",
        }
        return _propose_action(store, state, budget, action)

    if route != "return":
        return _needs_info(store, state, budget, "Уточніть тип звернення.")
    if order["status"] != "delivered":
        policy_reason = (
            "Повернення можливе лише після отримання замовлення; "
            f"поточний статус: {order.get('status_label') or order['status']}."
        )
        _record(
            store,
            state,
            budget,
            kind="code",
            name="check_return_policy",
            status="rejected",
            received={"status": order["status"]},
            returned={"allowed": False, "reason": policy_reason},
        )
        state["facts"]["policy_reason"] = policy_reason
        return _finish(
            store,
            state,
            budget,
            outcome="policy_rejected",
            terminal_status="completed",
        )
    if intent.get("reason") in {None, "unknown"}:
        return _needs_info(
            store, state, budget, "Уточніть причину повернення товару."
        )
    item = None
    if matched_sku:
        item = workflow_tools.catalog_item(order, matched_sku)
    if item is None:
        item, item_error = rules.choose_item(order, intent.get("item_query"))
        if item_error:
            return _needs_info(store, state, budget, item_error)
    quantity = intent.get("quantity")
    if quantity is None:
        if item["quantity"] == 1:
            quantity = 1
        else:
            return _needs_info(
                store,
                state,
                budget,
                "Уточніть кількість товару для повернення.",
            )
    if quantity > item["quantity"]:
        state["facts"]["policy_reason"] = (
            f"У замовленні є лише {item['quantity']} шт. цього товару."
        )
        return _finish(
            store,
            state,
            budget,
            outcome="policy_rejected",
            terminal_status="completed",
        )
    preflight_data = _shop_step(
        store,
        state,
        budget,
        "get_return_policy_facts",
        {"sku": item["sku"]},
        lambda: _policy_facts(order, item, intent["reason"], state["customer_id"]),
    )
    preflight = preflight_data["reason"]
    _record(
        store,
        state,
        budget,
        kind="code",
        name="check_return_policy",
        status="rejected" if preflight else "passed",
        received={
            "status": order["status"],
            "reason": intent["reason"],
            "quantity": quantity,
        },
        returned={"allowed": not preflight, "reason": preflight},
    )
    if preflight:
        state["facts"]["policy_reason"] = preflight
        return _finish(
            store,
            state,
            budget,
            outcome="policy_rejected",
            terminal_status="completed",
        )
    state["item"] = {
        "sku": item["sku"],
        "name": item["name"],
        "quantity": quantity,
    }
    state["facts"].update(
        {"item_name": item["name"], "return_reason": intent["reason"]}
    )
    action = {
        "operation": "create_return",
        "arguments": {
            "order_id": order["order_id"],
            "sku": item["sku"],
            "reason": intent["reason"],
            "quantity": quantity,
            "comment": "",
        },
        "justification": (
            f"Клієнт просить повернути {item['name']}; "
            "попередня перевірка правил пройдена."
        ),
    }
    return _propose_action(store, state, budget, action)


def _propose_action(
    store: Store, state: dict, budget: Budget, action: dict
) -> dict:
    budget.check(state)
    key = rules.action_fingerprint(state["customer_id"], action)
    existing = store.find_action(key)
    if existing is not None:
        if existing["status"] == "completed" and existing.get("result_json"):
            result = json.loads(existing["result_json"])
            state["action_result"] = result
            state["facts"]["existing_action"] = True
            state["facts"].update(result)
            _record(
                store,
                state,
                budget,
                kind="code",
                name="deduplicate_action",
                status="reused_completed_action",
                received={"operation": action["operation"]},
                returned={"result": result},
            )
            return _finish(
                store,
                state,
                budget,
                outcome="action_completed",
                terminal_status="completed",
            )
        state["facts"]["handoff_reason"] = (
            "Така сама дія вже очікує оператора або проходить перевірку."
        )
        state["facts"]["existing_run_id"] = existing["run_id"]
        return _finish(
            store,
            state,
            budget,
            outcome="operator_handoff",
            terminal_status="handed_off",
        )

    action["idempotency_key"] = key
    state["proposed_action"] = action
    state["status"] = "awaiting_operator"
    budget.check(state)
    add_step(
        state,
        kind="human",
        name="operator_confirmation",
        status="waiting",
        received={
            "operation": action["operation"],
            "arguments": action["arguments"],
            "justification": action["justification"],
            "facts": state["facts"],
        },
        returned={"decision": "pending"},
    )
    record = store.reserve_action(state["id"], key, action, state)
    if record["status"] != "pending" or record["run_id"] != state["id"]:
        state.clear()
        state.update(store.get_run(state["id"]))
        if record["status"] == "completed" and record.get("result_json"):
            result = json.loads(record["result_json"])
            state["action_result"] = result
            state["facts"]["existing_action"] = True
            state["facts"].update(result)
            return _finish(
                store, state, budget, outcome="action_completed", terminal_status="completed"
            )
        state["facts"]["handoff_reason"] = (
            "Така сама дія вже очікує оператора або проходить перевірку."
        )
        return _finish(
            store,
            state,
            budget,
            outcome="operator_handoff",
            terminal_status="handed_off",
        )
    budget.checkpoint()
    return state


def _policy_facts(order: dict, item: dict, reason: str, customer_id: str) -> tuple[dict, float]:
    message, product, elapsed = workflow_tools.return_preflight(
        order, item, reason, customer_id
    )
    return {
        "reason": message,
        "returnable": product.get("returnable"),
        "warranty_months": product.get("warranty_months"),
    }, elapsed


def start(
    customer_id: str,
    text: str,
    *,
    store: Store | None = None,
    mode: str = "workflow",
) -> dict:
    selected_store = store if store is not None else get_store()
    if not isinstance(customer_id, str) or not customer_id:
        raise ValueError("Потрібно вибрати клієнта.")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Текст звернення не може бути порожнім.")
    if len(text) > 4000:
        raise ValueError("Звернення перевищує дозволені 4000 символів.")
    state = new_state(customer_id, text.strip(), mode)
    state["limits"].update(
        {
            "max_steps": MAX_STEPS,
            "timeout_seconds": TIMEOUT_SECONDS,
            "token_budget": TOKEN_BUDGET,
        }
    )
    selected_store.create_run(state)
    budget = Budget(state)
    try:
        budget.check(
            state,
            model_call=True,
            reserve_tokens=workflow_model.parse_token_reservation(
                state["request_text"]
            ),
        )
        started = time.perf_counter()
        intent, meta = workflow_model.parse_request(
            state["request_text"], timeout=budget.remaining_seconds(state)
        )
        _model_usage(state, meta)
        _record(
            selected_store,
            state,
            budget,
            kind="model",
            name="parse_request",
            status="ok",
            received={"text": state["request_text"]},
            returned=intent,
            elapsed=float(meta.get("elapsed_seconds", time.perf_counter() - started)),
        )
        if state["limits"]["tokens_used"] > TOKEN_BUDGET:
            raise LimitReached(
                "token_budget",
                "Фактична кількість токенів перевищила бюджет звернення.",
            )
        state["intent"] = intent
        _record(
            selected_store,
            state,
            budget,
            kind="code",
            name="validate_intent_schema",
            status="passed",
            received={"intent": intent.get("intent")},
            returned={"schema_valid": True, "multiple_actions": intent["multiple_actions"]},
        )
        return _handle_intent(selected_store, state, budget, intent)
    except LimitReached as exc:
        return _stop(selected_store, state, budget, exc)
    except workflow_model.ModelError as exc:
        state["error"] = {"code": exc.code, "message": str(exc)}
        state["facts"]["handoff_reason"] = "Не вдалося перевірити звернення моделлю."
        _record(
            selected_store,
            state,
            budget,
            kind="model",
            name="parse_request",
            status="failed",
            returned={"code": exc.code, "message": str(exc)},
        )
        state["answer"] = rules.fallback_reply("operator_handoff", state["facts"], None)
        _set_status(selected_store, state, "failed", error=state["error"])
        return state
    except workflow_tools.ToolFailure as exc:
        state["error"] = {"code": exc.code, "message": str(exc)}
        state["facts"]["handoff_reason"] = (
            "Сервіс магазину тимчасово недоступний; дані не вдалося перевірити."
            if exc.code in {"unavailable", "timeout"}
            else "Замовлення не знайдено або воно недоступне."
        )
        return _finish(
            selected_store,
            state,
            budget,
            outcome="operator_handoff",
            terminal_status="failed" if exc.code in {"unavailable", "timeout"} else "needs_info",
        )
    except StoreError:
        state["error"] = {"code": "internal", "message": "Не вдалося зберегти стан звернення."}
        state["answer"] = rules.fallback_reply("error", state["facts"], None)
        _set_status(selected_store, state, "failed", error=state["error"])
        return state


def _recheck_action(
    store: Store, state: dict, budget: Budget, action: dict
) -> tuple[dict | None, str | None]:
    def run_recheck():
        order, existing, reason, elapsed = workflow_tools.recheck_action(
            action,
            state["customer_id"],
            max_elapsed=budget.remaining_seconds(state),
        )
        return {
            "order": order,
            "existing_return": existing,
            "reason": reason,
        }, elapsed

    result = _shop_step(
        store,
        state,
        budget,
        "recheck_before_mutation",
        {"operation": action["operation"], "arguments": action["arguments"]},
        run_recheck,
    )
    order = result["order"]
    existing = result["existing_return"]
    reason = result["reason"]
    _record(
        store,
        state,
        budget,
        kind="code",
        name="recheck_before_mutation",
        status="rejected" if reason else "passed",
        received={"operation": action["operation"]},
        returned={
            "allowed": not reason,
            "already_exists": existing is not None,
            "reason": reason,
        },
    )
    if existing is not None:
        return {"existing_return": existing}, None
    return order, reason


def resume(
    run_id: str,
    *,
    approved: bool,
    comment: str = "",
    operator_id: str = "operator",
    store: Store | None = None,
) -> dict:
    selected_store = store if store is not None else get_store()
    state = selected_store.get_run(run_id)
    if state["status"] != "awaiting_operator":
        raise DuplicateDecision("Звернення вже не очікує рішення оператора.")
    if state["limits"]["step_count"] + 6 > MAX_STEPS:
        return selected_store.stop_pending_action(
            run_id,
            state["proposed_action"]["idempotency_key"],
            "Не вистачає кроків для безпечного виконання після підтвердження.",
        )
    if float(state["limits"]["elapsed_seconds"]) + 1 >= TIMEOUT_SECONDS:
        return selected_store.stop_pending_action(
            run_id,
            state["proposed_action"]["idempotency_key"],
            "Час автоматичної обробки вичерпано до рішення оператора.",
        )
    budget = Budget(state)
    state, action_record = selected_store.claim_decision(
        run_id,
        state["proposed_action"]["idempotency_key"],
        approved,
        operator_id,
        comment[:500],
    )
    action = json.loads(action_record["action_json"])
    if not approved:
        selected_store.finish_action(
            state["proposed_action"]["idempotency_key"],
            "rejected",
            {"comment": comment[:500]},
        ) if action_record["status"] == "executing" else None
        state["action_result"] = {"status": "rejected", "comment": comment[:500]}
        state["facts"]["operator_comment"] = comment[:500]
        return _finish(
            selected_store,
            state,
            budget,
            outcome="operator_rejected",
            terminal_status="rejected",
        )

    try:
        order, recheck_error = _recheck_action(
            selected_store, state, budget, action
        )
        if recheck_error:
            selected_store.finish_action(
                state["proposed_action"]["idempotency_key"],
                "rejected",
                {"reason": recheck_error},
            )
            state["facts"]["policy_reason"] = recheck_error
            state["action_result"] = {"status": "not_executed"}
            return _finish(
                selected_store,
                state,
                budget,
                outcome="policy_rejected",
                terminal_status="completed",
            )
        if order and "existing_return" in order:
            result = order["existing_return"]
        else:
            budget.reserve(
                state,
                steps=3,
                tokens=workflow_model.reply_token_reservation(
                    state["request_text"], state["facts"], "action_completed"
                ),
                seconds=1.0,
            )
            result = _shop_step(
                selected_store,
                state,
                budget,
                action["operation"],
                action["arguments"],
                lambda: workflow_tools.execute_action(
                    action, state["customer_id"], prechecked=True
                ),
            )
        selected_store.finish_action(
            state["proposed_action"]["idempotency_key"], "completed", result
        )
        state["action_result"] = result
        state["facts"].update(result)
        return _finish(
            selected_store,
            state,
            budget,
            outcome="action_completed",
            terminal_status="completed",
        )
    except LimitReached as exc:
        selected_store.finish_action(
            state["proposed_action"]["idempotency_key"],
            "rejected",
            {"reason": str(exc)},
        )
        state["error"] = {"code": exc.code, "message": str(exc)}
        state["facts"]["stop_reason"] = str(exc)
        return _finish(
            selected_store,
            state,
            budget,
            outcome="stopped",
            terminal_status="stopped",
        )
    except workflow_tools.ToolFailure as exc:
        selected_store.finish_action(
            state["proposed_action"]["idempotency_key"],
            "uncertain" if exc.code in {"unavailable", "timeout"} else "rejected",
            {"code": exc.code, "message": str(exc)},
        )
        state["error"] = {"code": exc.code, "message": str(exc)}
        state["facts"]["handoff_reason"] = (
            "Після підтвердження не вдалося безпечно перевірити або виконати дію."
        )
        return _finish(
            selected_store,
            state,
            budget,
            outcome="operator_handoff",
            terminal_status="failed" if exc.code in {"unavailable", "timeout"} else "handed_off",
        )


def get_run(run_id: str, *, store: Store | None = None) -> dict:
    selected_store = store if store is not None else get_store()
    return selected_store.get_run(run_id)


def list_pending(*, store: Store | None = None) -> list[dict]:
    selected_store = store if store is not None else get_store()
    return selected_store.list_pending()


def get_store() -> Store:
    global _default_store
    if _default_store is None:
        _default_store = Store()
    return _default_store
