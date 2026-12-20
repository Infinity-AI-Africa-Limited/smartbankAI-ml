"""
SmartBank AI — Agent Orchestrator
Central router with circuit breaker, audit logging, and multi-agent aggregation.
Port: 8001
"""
import time
import logging
import asyncio
from datetime import datetime, timezone
from enum import Enum
from collections import defaultdict
from fastapi import FastAPI, Depends, HTTPException, Request
from pydantic import BaseModel
from typing import Any, Optional
import httpx
import sys
sys.path.append("/app")

from shared.middleware.auth import (
    audit_log_middleware,
    require_secure_configuration,
    verify_service_token,
)
from shared.schemas.orchestrator_v1 import (
    AdvisoryExplanation,
    AmlFeatures,
    AdvisoryResponseV1,
    CONTRACT_VERSION,
    CreditFeatures,
    CustomerFeatures,
    HealthResponseV1,
    ModelMetadata,
    OrchestratorRequestV1,
    RequestType,
    TransactionFeatures,
    AssistantFeatures,
)
from shared.utils.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()
app = FastAPI(title="SmartBank AI — Agent Orchestrator", version="1.0.0")
app.middleware("http")(audit_log_middleware)

_start_time = time.time()


@app.on_event("startup")
async def enforce_secure_configuration() -> None:
    """Refuse to serve traffic without a usable service token."""
    require_secure_configuration()

# ── Agent registry ────────────────────────────────────────────────────────────

AGENT_URLS = {
    "fraud_detection":       "http://fraud-detection:8002",
    "credit_risk":           "http://credit-risk:8003",
    "aml_compliance":        "http://aml-compliance:8004",
    "personalization":       "http://personalization:8005",
    "predictive_analytics":  "http://predictive-analytics:8006",
    "conversational_ai":     "http://conversational-ai:8007",
    "smart_dashboard":       "http://smart-dashboard:8008",
    "data_aggregation":      "http://data-aggregation:8009",
}

# ── Circuit breaker ───────────────────────────────────────────────────────────

class CircuitState(str, Enum):
    CLOSED = "CLOSED"       # Normal operation
    OPEN = "OPEN"           # Failing — reject requests
    HALF_OPEN = "HALF_OPEN" # Testing recovery

class CircuitBreaker:
    FAILURE_THRESHOLD = 5
    RECOVERY_TIMEOUT = 30  # seconds

    def __init__(self):
        self._state: dict[str, CircuitState] = defaultdict(lambda: CircuitState.CLOSED)
        self._failures: dict[str, int] = defaultdict(int)
        self._last_failure: dict[str, float] = defaultdict(float)

    def is_open(self, agent: str) -> bool:
        if self._state[agent] == CircuitState.OPEN:
            if time.time() - self._last_failure[agent] > self.RECOVERY_TIMEOUT:
                self._state[agent] = CircuitState.HALF_OPEN
                return False
            return True
        return False

    def record_success(self, agent: str):
        self._failures[agent] = 0
        self._state[agent] = CircuitState.CLOSED

    def record_failure(self, agent: str):
        self._failures[agent] += 1
        self._last_failure[agent] = time.time()
        if self._failures[agent] >= self.FAILURE_THRESHOLD:
            self._state[agent] = CircuitState.OPEN
            logger.warning("Circuit OPEN for agent: %s", agent)

    def status(self) -> dict:
        return {agent: self._state[agent] for agent in AGENT_URLS}


circuit_breaker = CircuitBreaker()


async def verify_platform_request(request: Request) -> None:
    """Protect the private platform boundary; browser clients must never call this service."""
    await verify_service_token(request)
    if request.headers.get("X-Client-ID") != settings.orchestrator_allowed_client_id:
        raise HTTPException(status_code=403, detail="Unsupported service client")


# ── HTTP client ───────────────────────────────────────────────────────────────

# Client errors that signal an overloaded or timed-out agent rather than a bad request.
CLIENT_ERRORS_COUNTED_AS_OUTAGE = frozenset({408, 429})


async def call_agent(agent_name: str, endpoint: str, payload: dict, timeout_seconds: float = 10.0) -> dict:
    if circuit_breaker.is_open(agent_name):
        logger.warning("Circuit open for %s — returning fallback", agent_name)
        return {
            "agent": agent_name,
            "status": "unavailable",
            "fallback": True,
            "message": f"{agent_name} is temporarily unavailable. Human review required.",
        }

    base_url = AGENT_URLS[agent_name]
    headers = {"X-Service-Token": settings.service_auth_token, "X-Client-ID": "orchestrator"}

    failed = {
        "agent": agent_name,
        "status": "error",
        "fallback": True,
        "message": "Agent call failed. Human review required.",
    }
    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            response = await client.post(f"{base_url}{endpoint}", json=payload, headers=headers)
        if response.status_code in CLIENT_ERRORS_COUNTED_AS_OUTAGE or response.status_code >= 500:
            response.raise_for_status()
        if response.status_code >= 400:
            # The agent is up and refused this request. Counting that as an outage
            # would let invalid requests open the circuit and take the agent
            # offline for every tenant. 401/403 mean a service-token mismatch.
            log = logger.error if response.status_code in (401, 403) else logger.warning
            log("Agent %s refused the request with HTTP %s", agent_name, response.status_code)
            return {**failed, "message": "Agent refused the request. Human review required."}
        result = response.json()
        circuit_breaker.record_success(agent_name)
        return result
    except Exception:
        circuit_breaker.record_failure(agent_name)
        # Logged in full for operators; never returned to the caller, because the
        # detail can carry internal hostnames, payload fragments or stack context.
        logger.exception("Agent %s call failed", agent_name)
        return failed


# ── Request models ────────────────────────────────────────────────────────────

class HealthSummary(BaseModel):
    orchestrator: str = "ok"
    agents: dict
    circuit_breaker: dict
    uptime_seconds: float


def validate_payload(request_type: RequestType, payload: dict[str, Any]) -> dict[str, Any]:
    """Validate request-type payloads and reject unnecessary or unexpected fields."""
    model_by_type = {
        RequestType.FRAUD_CHECK: TransactionFeatures,
        RequestType.AML_CHECK: AmlFeatures,
        RequestType.CREDIT_ASSESSMENT: CreditFeatures,
        RequestType.RECOMMEND: CustomerFeatures,
        RequestType.CHAT: AssistantFeatures,
    }
    try:
        return model_by_type[request_type].model_validate(payload).model_dump(mode="json", exclude_none=True)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid minimised feature payload: {str(exc)}") from exc


def normalize_confidence(value: Any) -> Optional[float]:
    """Accept a calibrated 0-1 confidence, or nothing.

    Agents publish confidence on one documented scale. A value outside it is
    dropped rather than rescaled: guessing whether 0.5 meant a probability or a
    percentage would write a fabricated number into the advisory audit record,
    which the platform retains as evidence for a human reviewer.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not 0.0 <= float(value) <= 1.0:
        logger.warning("Discarding out-of-range confidence value from agent")
        return None
    return float(value)


def _is_unavailable(result: dict[str, Any]) -> bool:
    return bool(result.get("fallback")) or result.get("status") in {"error", "unavailable"}


def _extract(result: dict[str, Any]) -> dict[str, Any]:
    payload = result.get("payload", result)
    return payload if isinstance(payload, dict) else {"value": payload}


# Agents name their advisory field differently; the credit agent deliberately uses
# `advisory_recommendation` so nothing downstream can mistake it for a decision.
RECOMMENDATION_KEYS = ("advisory_recommendation", "recommendation", "decision")
NARRATIVE_KEYS = ("narrative", "explanation", "sar_narrative")


def sar_review_advice(payload: dict[str, Any]) -> Optional[str]:
    """State the AML agent's `sar_review_recommended` flag as advice to the MLRO.

    Without this the flag was dropped: AML responses reached the platform with
    no recommendation even when the model recommended a suspicious-activity
    review. The wording keeps the decision and any filing with the MLRO.
    """
    flag = payload.get("sar_review_recommended")
    if flag is True:
        return (
            "Refer to the MLRO: the model recommends a suspicious-activity review. "
            "Advisory only; any SAR decision and filing remain with the MLRO."
        )
    if flag is False:
        return (
            "The model does not indicate a suspicious-activity review. "
            "Advisory only; continue standard monitoring and analyst review."
        )
    return None


def narrative_of(source: dict[str, Any]) -> Optional[Any]:
    return next((source[key] for key in NARRATIVE_KEYS if source.get(key)), None)


def normalise_advisory_result(
    request: OrchestratorRequestV1,
    agent_results: list[tuple[str, dict[str, Any]]],
    latency_ms: float,
) -> AdvisoryResponseV1:
    """Convert heterogeneous agent outputs into one explicit, human-review-only envelope.

    The first route is the primary agent and owns the recommendation. Supporting
    agents contribute factors and narrative only. If the primary agent is
    unavailable the whole response is `unavailable`: an advisory response with no
    recommendation would otherwise read to the platform as a successful call.
    """
    received_at = datetime.now(timezone.utc)
    base: dict[str, Any] = {
        "correlation_id": request.correlation_id,
        "request_type": request.request_type,
        "human_review_required": True,
        "received_at": received_at,
        "latency_ms": round(latency_ms, 2),
    }

    if not agent_results:
        return AdvisoryResponseV1(
            status="unavailable",
            recommendation="No agent was routed for this request; route to the configured human-review workflow.",
            **base,
        )

    primary_agent, primary_result = agent_results[0]
    supporting = agent_results[1:]

    if _is_unavailable(primary_result):
        return AdvisoryResponseV1(
            status="unavailable",
            recommendation="ML service unavailable; route to the configured human-review workflow.",
            **base,
        )

    payload = _extract(primary_result)

    recommendation = next(
        (payload[key] for key in RECOMMENDATION_KEYS if payload.get(key) is not None),
        None,
    )
    if recommendation is None:
        recommendation = sar_review_advice(payload)
    if recommendation is None:
        recommendation = primary_result.get("recommendation")
    if recommendation is not None:
        recommendation = str(recommendation)

    narratives: list[str] = []
    primary_narrative = narrative_of(payload) or primary_result.get("message")
    if primary_narrative:
        narratives.append(str(primary_narrative))

    def collect_factors(source: dict[str, Any], agent: str) -> list[dict[str, Any]]:
        raw = source.get("top_factors") or source.get("factors") or []
        if not isinstance(raw, list):
            return []
        return [{**factor, "agent": agent} for factor in raw if isinstance(factor, dict)]

    top_factors = collect_factors(payload, primary_agent)

    degraded: list[str] = []
    for agent_name, result in supporting:
        if _is_unavailable(result):
            degraded.append(agent_name)
            continue
        support_payload = _extract(result)
        top_factors.extend(collect_factors(support_payload, agent_name))
        support_narrative = narrative_of(support_payload)
        if support_narrative:
            narratives.append(f"{agent_name}: {support_narrative}")

    if degraded:
        narratives.append(
            "Supporting signal unavailable from: " + ", ".join(sorted(degraded))
            + ". Treat this recommendation as partial and escalate to human review."
        )

    agent_name = primary_result.get("agent") or payload.get("agent") or primary_agent
    model = ModelMetadata(
        agent=str(agent_name),
        model_name=str(payload["model_name"]) if payload.get("model_name") else None,
        model_version=str(payload["model_version"]) if payload.get("model_version") else None,
    )

    summary = " ".join(narratives)[:4000] if narratives else None

    return AdvisoryResponseV1(
        status="advisory",
        recommendation=recommendation,
        confidence=normalize_confidence(
            payload["confidence"] if "confidence" in payload else primary_result.get("confidence")
        ),
        explanation=AdvisoryExplanation(summary=summary, top_factors=top_factors[:20]),
        model=model,
        **base,
    )


# ── Routing logic ─────────────────────────────────────────────────────────────

ROUTE_MAP = {
    "fraud_check":        [("fraud_detection",      "/predict")],
    "fraud_explain":      [("fraud_detection",      "/explain")],
    # Credit features carry no transaction, so the fraud agent cannot score them:
    # the supporting call was always rejected and, counted as an outage, opened
    # the fraud circuit for real fraud checks. Request fraud_check separately.
    "credit_assessment":  [("credit_risk",           "/predict")],
    "aml_check":          [("aml_compliance",        "/analyse")],
    "recommend":          [("personalization",       "/recommend")],
    "chat":               [("conversational_ai",     "/chat")],
    "insights":           [("smart_dashboard",       "/insights")],
    "segment":            [("smart_dashboard",       "/segment")],
    "churn":              [("predictive_analytics",  "/predict/churn")],
    "cashflow":           [("predictive_analytics",  "/predict/cashflow")],
    "volume_forecast":    [("predictive_analytics",  "/predict/volume")],
    "normalise":          [("data_aggregation",      "/normalise")],
}


@app.get("/health")
async def health():
    # Check all agent health endpoints in parallel
    async def check_agent(name: str, url: str):
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"{url}/health")
                return name, "ok" if r.status_code == 200 else "degraded"
        except Exception:
            return name, "unreachable"

    results = await asyncio.gather(*[check_agent(n, u) for n, u in AGENT_URLS.items()])
    agent_statuses = dict(results)

    status = "ok" if all(state == "ok" for state in agent_statuses.values()) else "degraded"
    return {
        **HealthResponseV1(status=status, contract_versions=[CONTRACT_VERSION], agents=agent_statuses).model_dump(),
        "circuit_breaker": circuit_breaker.status(),
        "uptime_seconds": round(time.time() - _start_time, 1),
    }


async def route_agents(request_type: str, payload: dict[str, Any]) -> tuple[list[tuple[str, dict[str, Any]]], float]:
    """Route validated data to agents and return aggregate result plus latency.

    Targets are resolved only from ROUTE_MAP. The caller cannot name an agent or
    an endpoint: a caller-supplied endpoint would be concatenated onto the agent
    base URL and could redirect the request, and its service token, off-cluster.
    """
    start = time.monotonic()
    routes = ROUTE_MAP.get(request_type)

    if not routes:
        raise HTTPException(status_code=400, detail=f"Unknown request_type: {request_type}")

    # Execute all required agent calls (parallel where multiple agents needed)
    tasks = [call_agent(agent, endpoint, payload) for agent, endpoint in routes]
    results = await asyncio.gather(*tasks)

    latency = (time.monotonic() - start) * 1000
    # The first route is the primary agent: it owns the recommendation. Any further
    # routes are supporting signal. Returning them separately keeps the primary
    # result addressable instead of burying it in an opaque aggregate.
    return [(routes[i][0], results[i]) for i in range(len(results))], latency


@app.post("/v1/route", response_model=AdvisoryResponseV1, dependencies=[Depends(verify_platform_request)])
async def route_v1(req: OrchestratorRequestV1):
    """Private contract endpoint. Every response is advisory and requires human review."""
    payload = validate_payload(req.request_type, req.payload)
    agent_results, latency = await route_agents(req.request_type.value, payload)
    return normalise_advisory_result(req, agent_results, latency)


@app.get("/circuit-breaker/status", dependencies=[Depends(verify_platform_request)])
async def cb_status():
    return circuit_breaker.status()


@app.post("/circuit-breaker/reset/{agent_name}", dependencies=[Depends(verify_platform_request)])
async def cb_reset(agent_name: str):
    if agent_name not in AGENT_URLS:
        raise HTTPException(status_code=404, detail=f"Unknown agent: {agent_name}")
    circuit_breaker.record_success(agent_name)
    return {"agent": agent_name, "state": "CLOSED"}
