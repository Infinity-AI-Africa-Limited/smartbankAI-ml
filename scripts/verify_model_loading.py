"""Assert every agent actually loaded its model, not merely that it answers.

An agent with no artefact falls back to a stub and still returns HTTP 200 from
/health, so a green health check proves the process is up and nothing about
whether it can score anything. The advisory paths then return fallbacks that
read like results. This checks the `model_loaded` flag the agents publish.

Where this runs matters. Agents are private: the hardened Compose file and the
Kubernetes services publish only the orchestrator, so this gate cannot reach
them from the host and is not meant to. It runs *inside* the network and
addresses agents by service name:

    docker compose -f infra/docker/docker-compose.yml run --rm --no-deps \\
      -v "$PWD:/repo" -w /repo --entrypoint python \\
      orchestrator scripts/verify_model_loading.py

It deliberately does not go through the orchestrator's own /health. That
endpoint reports reachability only and cannot express `model_loaded` under the
pinned contract version, and adding an undocumented field to a contract both
repositories pin by hash is not a change to smuggle into a gate.

`--base-url` covers the one case where agents are reachable by port on a single
host: a developer who has published them locally. It is not the deployed shape.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

# Mirrors orchestrator.main.AGENT_URLS, which is the routing table the
# orchestrator itself uses. tests/unit/test_model_loading_gate.py asserts the two
# agree, so a service renamed in one place fails CI rather than leaving this gate
# silently probing a host that no longer exists.
#
# The orchestrator is deliberately absent: it routes and holds no model.
AGENT_HEALTH_URLS = {
    "fraud-detection": "http://fraud-detection:8002",
    "credit-risk": "http://credit-risk:8003",
    "aml-compliance": "http://aml-compliance:8004",
    "personalization": "http://personalization:8005",
    "predictive-analytics": "http://predictive-analytics:8006",
    "conversational-ai": "http://conversational-ai:8007",
    "smart-dashboard": "http://smart-dashboard:8008",
    "data-aggregation": "http://data-aggregation:8009",
}


def agent_base_urls(base_url: str | None) -> dict[str, str]:
    """Resolve each agent's base URL, optionally rehosting onto one published host."""
    if base_url is None:
        return dict(AGENT_HEALTH_URLS)
    host = base_url.rstrip("/")
    return {
        agent: f"{host}:{url.rsplit(':', 1)[1]}"
        for agent, url in AGENT_HEALTH_URLS.items()
    }


def fetch_health(url: str, timeout: float) -> dict:
    # Refuse anything but HTTP(S) at the point of use rather than suppressing the
    # audit: a file: or custom scheme here would read the runner's filesystem.
    if not url.startswith(("http://", "https://")):
        raise RuntimeError(f"refusing non-HTTP scheme in {url!r}")
    request = urllib.request.Request(url, headers={"X-Client-ID": "ci-model-gate"})  # noqa: S310 - scheme checked above
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - scheme checked above
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=None,
        help=(
            "Scheme and host without a port, for the uncommon case of agents published "
            "on one host. Omit it to address agents by service name from inside the network."
        ),
    )
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()

    if args.base_url is not None and not args.base_url.startswith(("http://", "https://")):
        print("--base-url must include a scheme", file=sys.stderr)
        return 2

    targets = agent_base_urls(args.base_url)

    failures: list[str] = []
    for agent, base in sorted(targets.items()):
        url = f"{base}/health"
        try:
            payload = fetch_health(url, args.timeout)
        except (urllib.error.URLError, RuntimeError, TimeoutError, json.JSONDecodeError) as error:
            failures.append(f"{agent}: health unreachable or unreadable at {url} ({error})")
            continue

        loaded = payload.get("model_loaded")
        if loaded is True:
            print(f"  loaded      {agent}")
        elif loaded is False:
            print(f"  STUB MODE   {agent}")
            failures.append(
                f"{agent}: reports model_loaded=false, so it is serving stub responses. "
                "Generate artefacts before promoting this stack."
            )
        else:
            failures.append(f"{agent}: /health omits model_loaded (got {loaded!r})")

    if failures:
        print("\nModel loading gate failed:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        if args.base_url is None:
            print(
                "\nThis gate addresses agents by service name and must run inside the "
                "network. From the host, see the invocation in this script's docstring.",
                file=sys.stderr,
            )
        return 1

    print(f"\nAll {len(targets)} agents report a loaded model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
