import json
from types import SimpleNamespace

import pytest

from agent.refund_agent import evaluate_refund_policy, run_refund_agent


def test_refund_policy():
    approved, _ = evaluate_refund_policy(days_since_delivery=1, reason="normal return")
    assert approved is True

    approved_issue, _ = evaluate_refund_policy(days_since_delivery=20, reason="wrong item delivered")
    assert approved_issue is True

    denied, note = evaluate_refund_policy(days_since_delivery=15, reason="changed my mind")
    assert denied is False
    assert "15 days" in note


@pytest.mark.asyncio
async def test_refund_agent_tool_calling_loop():
    responses = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="call_1",
                                function=SimpleNamespace(name="lookup_order", arguments=json.dumps({"order_id": "ORD-101"})),
                            )
                        ],
                    )
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="call_2",
                                function=SimpleNamespace(
                                    name="issue_refund",
                                    arguments=json.dumps({"order_id": "ORD-101", "reason": "wrong item"}),
                                ),
                            )
                        ],
                    )
                )
            ]
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Refund approved for ORD-101 (INR 340).", tool_calls=[]))]
        ),
    ]
    calls: list[tuple[str, str]] = []

    class FakeCompletions:
        async def create(self, **_kwargs):
            return responses.pop(0)

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    async def fake_exec(name: str, args: str) -> str:
        calls.append((name, args))
        if name == "lookup_order":
            return json.dumps({"order_id": "ORD-101", "amount_inr": 340.0, "days_since_delivery": 1})
        return json.dumps({"order_id": "ORD-101", "refund_status": "approved", "amount_inr": 340.0})

    reply = await run_refund_agent(
        "Please refund ORD-101, wrong item delivered.",
        api_key="tmt_test",
        client=fake_client,
        tool_executor=fake_exec,
    )

    assert "ORD-101" in reply
    assert "approved" in reply.lower()
    assert [c[0] for c in calls] == ["lookup_order", "issue_refund"]
