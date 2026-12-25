import argparse
import asyncio
import json
from typing import Any

from openai import AsyncOpenAI
from sqlalchemy import select

from shared.config import get_settings
from shared.db import AsyncSessionLocal, init_db
from shared.models import Order

SEED_ORDERS = [
    Order(
        order_id="ORD-101",
        customer_name="Asha Rao",
        item="Masala Dosa Combo",
        amount_inr=340.0,
        status="delivered",
        days_since_delivery=1,
    ),
    Order(
        order_id="ORD-102",
        customer_name="Rohan Mehta",
        item="Paneer Biryani Bowl",
        amount_inr=420.0,
        status="delivered",
        days_since_delivery=15,
    ),
    Order(
        order_id="ORD-103",
        customer_name="Priya Nair",
        item="Cold Coffee & Wrap",
        amount_inr=280.0,
        status="delivered",
        days_since_delivery=0,
    ),
]

REFUND_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up a Tomato order by order_id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "Order ID such as ORD-101"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Approve or deny a refund for a Tomato order based on policy.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "reason"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are Tomato's refund-resolution agent. Always call lookup_order first to verify the order, "
    "then call issue_refund with the customer's reason. Refunds are approved if the item is damaged/wrong "
    "or within 7 days of delivery. Give a short, factual final answer."
)


def evaluate_refund_policy(days_since_delivery: int, reason: str) -> tuple[bool, str]:
    lowered = reason.lower()
    if any(word in lowered for word in ("wrong", "damaged", "missing", "spoiled", "cold")):
        return True, "Approved: item issue reported."
    if days_since_delivery <= 7:
        return True, "Approved: within 7-day refund window."
    return False, f"Denied: {days_since_delivery} days since delivery exceeds 7-day window."


async def seed_orders() -> None:
    await init_db()
    async with AsyncSessionLocal() as session:
        existing = set((await session.execute(select(Order.order_id))).scalars().all())
        missing = [order for order in SEED_ORDERS if order.order_id not in existing]
        if missing:
            session.add_all(missing)
            await session.commit()


async def lookup_order(order_id: str) -> dict[str, Any]:
    async with AsyncSessionLocal() as session:
        order = (await session.execute(select(Order).where(Order.order_id == order_id))).scalar_one_or_none()
        if order is None:
            return {"error": f"Order '{order_id}' not found."}
        return {
            "order_id": order.order_id,
            "customer_name": order.customer_name,
            "item": order.item,
            "amount_inr": order.amount_inr,
            "status": order.status,
            "days_since_delivery": order.days_since_delivery,
            "refund_status": order.refund_status,
        }


async def issue_refund(order_id: str, reason: str) -> dict[str, Any]:
    async with AsyncSessionLocal() as session:
        order = (await session.execute(select(Order).where(Order.order_id == order_id))).scalar_one_or_none()
        if order is None:
            return {"error": f"Order '{order_id}' not found."}
        approved, note = evaluate_refund_policy(order.days_since_delivery, reason)
        order.refund_status = "approved" if approved else "denied"
        order.refund_reason = reason
        await session.commit()
        return {
            "order_id": order.order_id,
            "refund_status": order.refund_status,
            "amount_inr": order.amount_inr if approved else 0.0,
            "note": note,
        }


async def execute_tool(name: str, arguments_json: str) -> str:
    args = json.loads(arguments_json or "{}")
    if name == "lookup_order":
        return json.dumps(await lookup_order(str(args.get("order_id", ""))))
    if name == "issue_refund":
        return json.dumps(await issue_refund(str(args.get("order_id", "")), str(args.get("reason", ""))))
    return json.dumps({"error": f"Unknown tool '{name}'"})


async def run_refund_agent(
    user_message: str,
    api_key: str,
    gateway_url: str | None = None,
    model: str = "auto",
    max_turns: int = 5,
    client: AsyncOpenAI | None = None,
    tool_executor=execute_tool,
) -> str:
    """Run the refund tool-calling loop exclusively through the Tomato gateway."""
    base_url = f"{(gateway_url or get_settings().gateway_url).rstrip('/')}/v1"
    openai_client = client or AsyncOpenAI(base_url=base_url, api_key=api_key)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    for _ in range(max_turns):
        response = await openai_client.chat.completions.create(
            model=model,
            messages=messages,
            tools=REFUND_TOOLS,
            tool_choice="auto",
        )
        message = response.choices[0].message
        tool_calls = message.tool_calls or []

        if not tool_calls:
            return message.content or ""

        messages.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ],
            }
        )
        for tc in tool_calls:
            result = await tool_executor(tc.function.name, tc.function.arguments)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "Reached maximum tool-calling turns without a final response."


async def _cli_main() -> None:
    parser = argparse.ArgumentParser(description="Run the Tomato refund-resolution agent through the gateway.")
    parser.add_argument("--api-key", required=True, help="Team API key issued by control_plane.")
    parser.add_argument("--message", required=True, help="Customer refund message (e.g. 'Refund ORD-101, wrong item').")
    parser.add_argument("--model", default="auto", help="Model name (defaults to 'auto').")
    parser.add_argument("--gateway-url", default=get_settings().gateway_url)
    args = parser.parse_args()

    await seed_orders()
    reply = await run_refund_agent(args.message, api_key=args.api_key, gateway_url=args.gateway_url, model=args.model)
    print(reply)


if __name__ == "__main__":
    asyncio.run(_cli_main())
