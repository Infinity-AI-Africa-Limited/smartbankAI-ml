"""Regression tests for the third P0 review round of the orchestrator.

  * AML advice is published as `sar_review_recommended` / `sar_narrative`, which
    normalisation never read: AML responses reached the platform with no
    recommendation even when the model recommended a suspicious-activity review.
  * `credit_assessment` also sent credit features to the fraud agent, which
    requires a transaction and rejected every call.
  * Every agent rejection counted as an outage, so that routine credit traffic
    opened the fraud circuit and real fraud checks became unavailable.
"""

from datetime import datetime, timezone
from uuid import uuid4

import httpx
import pytest

import orchestrator.main as orchestrator
from orchestrator.main import ROUTE_MAP, normalise_advisory_result
from shared.schemas.orchestrator_v1 import CONTRACT_VERSION, OrchestratorRequestV1, RequestType


def aml_request() -> OrchestratorRequestV1:
    return OrchestratorRequestV1(
        contract_version=CONTRACT_VERSION,
        correlation_id=uuid4(),
        tenant_id="tenant-1",
        request_type=RequestType.AML_CHECK,
        requested_at=datetime.now(timezone.utc),
        payload={},
    )


def aml_result(flagged: bool) -> dict:
    return {
        "agent": "aml_compliance",
        "payload": {
            "customer_id": "PARTY-1",
            "risk_score": 0.82 if flagged else 0.12,
            "risk_level": "high" if flagged else "low",
            "typologies_matched": ["structuring"] if flagged else [],
            "sar_review_recommended": flagged,
            "sar_narrative": "Twelve sub-threshold transfers in 48 hours." if flagged else None,
            "flagged_transactions": ["T1"] if flagged else [],
            "human_review_required": True,
        },
    }


# -- AML advice -----------------------------------------------------------------

def test_a_recommended_sar_review_reaches_the_platform_as_mlro_advice():
    response = normalise_advisory_result(aml_request(), [("aml_compliance", aml_result(True))], 5.0)

    assert response.status == "advisory"
    assert response.recommendation is not None, "the SAR review recommendation was dropped"
    assert "MLRO" in response.recommendation
    assert "suspicious-activity review" in response.recommendation
    # Advice, never authority: the filing decision stays with the MLRO.
    assert "remain with the MLRO" in response.recommendation
    assert response.human_review_required is True
    assert "Twelve sub-threshold transfers" in (response.explanation.summary or "")


def test_no_sar_review_is_stated_rather_than_left_blank():
    response = normalise_advisory_result(aml_request(), [("aml_compliance", aml_result(False))], 5.0)

    assert response.recommendation is not None
    assert "does not indicate a suspicious-activity review" in response.recommendation
    assert "Advisory only" in response.recommendation


def test_an_explicit_recommendation_still_takes_precedence():
    result = aml_result(True)
    result["payload"]["recommendation"] = "ESCALATE"
    response = normalise_advisory_result(aml_request(), [("aml_compliance", result)], 5.0)

    assert response.recommendation == "ESCALATE"


# -- Routing --------------------------------------------------------------------

def test_credit_assessment_routes_only_to_the_credit_agent():
    assert ROUTE_MAP["credit_assessment"] == [("credit_risk", "/predict")]


def test_supporting_routes_never_reuse_a_payload_model_meant_for_another_agent():
    # A supporting agent receives the primary agent's payload unchanged, so it must
    # be an agent that accepts that payload. Only credit ever broke this rule.
    for request_type, routes in ROUTE_MAP.items():
        agents = {agent for agent, _ in routes}
        assert not ({"credit_risk", "fraud_detection"} <= agents), request_type


# -- Circuit breaker accounting ---------------------------------------------------

@pytest.fixture
def agent_replies(monkeypatch):
    """Serve agent calls from a queue of (status, body) replies over a mock transport."""
    replies: list[tuple[int, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        status, body = replies.pop(0)
        if isinstance(body, (bytes, str)):
            return httpx.Response(status, content=body)
        return httpx.Response(status, json=body)

    real_client = httpx.AsyncClient

    class MockClient(real_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(orchestrator.httpx, "AsyncClient", MockClient)
    monkeypatch.setattr(orchestrator, "circuit_breaker", orchestrator.CircuitBreaker())
    return replies


def state(agent: str) -> str:
    return orchestrator.circuit_breaker.status()[agent].value


async def test_rejected_requests_never_open_the_circuit(agent_replies):
    threshold = orchestrator.CircuitBreaker.FAILURE_THRESHOLD
    agent_replies.extend([(422, {"detail": "invalid"})] * (threshold * 3))

    for _ in range(threshold * 3):
        result = await orchestrator.call_agent("fraud_detection", "/predict", {})
        assert result["fallback"] is True and result["status"] == "error"
        assert "refused" in result["message"]

    assert state("fraud_detection") == "CLOSED"


@pytest.mark.parametrize("status", [500, 503, 408, 429])
async def test_outages_open_the_circuit(agent_replies, status):
    threshold = orchestrator.CircuitBreaker.FAILURE_THRESHOLD
    agent_replies.extend([(status, {"detail": "down"})] * threshold)

    for _ in range(threshold):
        result = await orchestrator.call_agent("fraud_detection", "/predict", {})
        assert result["fallback"] is True

    assert state("fraud_detection") == "OPEN"


async def test_an_unreadable_success_counts_as_an_outage(agent_replies):
    threshold = orchestrator.CircuitBreaker.FAILURE_THRESHOLD
    agent_replies.extend([(200, "<html>proxy error</html>")] * threshold)

    for _ in range(threshold):
        result = await orchestrator.call_agent("fraud_detection", "/predict", {})
        assert result["fallback"] is True

    assert state("fraud_detection") == "OPEN"


async def test_a_success_returns_the_agent_body_and_resets_failures(agent_replies):
    agent_replies.extend([(503, {})] * 2 + [(200, {"agent": "fraud_detection", "payload": {"risk_score": 0.1}})])

    for _ in range(2):
        await orchestrator.call_agent("fraud_detection", "/predict", {})
    result = await orchestrator.call_agent("fraud_detection", "/predict", {})

    assert result == {"agent": "fraud_detection", "payload": {"risk_score": 0.1}}
    assert orchestrator.circuit_breaker._failures["fraud_detection"] == 0
    assert state("fraud_detection") == "CLOSED"
