"""Alert delivery: route threshold breaches to a webhook.

ADR 0003's boundary used to say alert delivery stays with the operator;
ADR 0007 moves the mechanism into the library while keeping the decision
where it belongs. A :class:`WebhookSink` is a generic HTTP POST endpoint
— Slack, Discord, a pager, or an internal gateway all accept one — and
the payload is the alerts' JSON, exactly what the batch report records.

The delivery path is deliberately small and honest:

* stdlib ``urllib`` only, so the dependency-free core install keeps
  running the whole monitoring stack (the CI claim, preserved).
* Delivery never raises: a sink that is down must not crash the batch
  job that found the alerts. The outcome comes back as a
  :class:`WebhookDelivery` the caller records, echoes, and pins in the
  report, and the scheduler decides what a failed delivery means.
* Retries are bounded and backoff is short: the job's cadence (nightly,
  or a CI schedule) is the real retry loop, and the next run re-evaluates
  the same thresholds anyway.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from forecastforge import __version__
from forecastforge.monitoring.alerts import Alert

__all__ = ["WebhookDelivery", "WebhookSink"]

#: Seconds between delivery attempts; short, because the batch cadence
#: is the real retry loop and the next run re-evaluates anyway.
_RETRY_BACKOFF_SECONDS = 1.0

#: The 2xx window a sink's answer must land in to count as delivered.
_SUCCESS_STATUS_MIN = 200
_SUCCESS_STATUS_MAX = 299


@dataclass(frozen=True, slots=True)
class WebhookDelivery:
    """The outcome of one delivery attempt, raised nowhere.

    Attributes:
        delivered: Whether the sink accepted the payload (HTTP 2xx).
        status_code: The sink's HTTP status, when it answered.
        attempts: How many attempts were made, retries included.
        detail: A one-line description for logs and the batch report.
        alert_count: How many alerts the payload carried.
    """

    delivered: bool
    status_code: int | None
    attempts: int
    detail: str
    alert_count: int

    def summary_line(self) -> str:
        """A compact one-line verdict for CLI rendering."""
        if self.delivered:
            return (
                f"webhook delivered: {self.alert_count} alert(s), "
                f"status {self.status_code}, {self.attempts} attempt(s)"
            )
        return (
            f"webhook NOT delivered after {self.attempts} attempt(s): {self.detail}"
            if self.alert_count
            else "webhook not needed: no alerts fired"
        )


@dataclass(frozen=True, slots=True)
class WebhookSink:
    """A generic HTTP webhook the batch job posts alerts to.

    Args:
        url: The endpoint to POST the alert payload to.
        headers: Extra headers the sink requires — an
            ``Authorization: Bearer …`` token, a signing secret, a
            ``Content-Type`` override. The credentials live in the
            deployment's configuration, never in the repository.
        timeout_seconds: The per-attempt socket timeout.
        attempts: Total attempts per delivery, retries included;
            ``1`` posts once and reports the outcome.

    Raises:
        ValueError: If the URL scheme is not http(s), the timeout is not
            positive, or ``attempts`` is not positive.
    """

    url: str
    headers: dict[str, str] = field(default_factory=dict)
    timeout_seconds: float = 5.0
    attempts: int = 2

    def __post_init__(self) -> None:
        if not (self.url.startswith("http://") or self.url.startswith("https://")):
            raise ValueError(f"webhook url must be an http(s) URL, got {self.url!r}")
        if self.timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {self.timeout_seconds}")
        if self.attempts <= 0:
            raise ValueError(f"attempts must be positive, got {self.attempts}")

    def payload(self, alerts: tuple[Alert, ...] | list[Alert]) -> dict[str, Any]:
        """The JSON body a delivery posts: provenance plus the alerts.

        Shaped after the batch report's own ``alerts`` block — same
        fields, same order — so a sink operator sees one format.
        """
        return {
            "source": "forecastforge-monitoring",
            "package_version": __version__,
            "sent_utc": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
            "alert_count": len(alerts),
            "alerts": [
                {
                    "monitor": alert.monitor,
                    "subject": alert.subject,
                    "message": alert.message,
                    "value": alert.value,
                    "threshold": alert.threshold,
                }
                for alert in alerts
            ],
        }

    def deliver(self, alerts: tuple[Alert, ...] | list[Alert]) -> WebhookDelivery:
        """POST the alerts to the sink; never raises, always reports.

        An empty alert list short-circuits: there is nothing to route,
        and the delivery outcome records that rather than POSTing an
        empty payload.

        Returns:
            A :class:`WebhookDelivery` whose ``delivered`` flag is true
            only when the sink answered HTTP 2xx within the attempts.
        """
        if not alerts:
            return WebhookDelivery(
                delivered=False,
                status_code=None,
                attempts=0,
                detail="no alerts to deliver",
                alert_count=0,
            )
        body = json.dumps(self.payload(alerts)).encode("utf-8")
        headers = {"Content-Type": "application/json", **self.headers}
        last_error = "the sink never answered"
        status_code: int | None = None
        for attempt in range(1, self.attempts + 1):
            # The scheme is validated at construction (http/https only);
            # S310's file:// and custom-scheme hazard is excluded there.
            request = urllib.request.Request(  # noqa: S310
                self.url,
                data=body,
                headers=headers,
                method="POST",
            )
            try:
                response = urllib.request.urlopen(  # noqa: S310 - scheme validated above
                    request, timeout=self.timeout_seconds
                )
                with response:
                    status_code = int(response.status)
                    if _SUCCESS_STATUS_MIN <= status_code <= _SUCCESS_STATUS_MAX:
                        return WebhookDelivery(
                            delivered=True,
                            status_code=status_code,
                            attempts=attempt,
                            detail=f"sink accepted the payload with status {status_code}",
                            alert_count=len(alerts),
                        )
                    last_error = f"sink answered status {status_code}"
            except urllib.error.HTTPError as error:
                status_code = int(error.code)
                last_error = f"sink answered status {error.code}"
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                last_error = f"connection failed: {error}"
            if attempt < self.attempts:
                time.sleep(_RETRY_BACKOFF_SECONDS)
        return WebhookDelivery(
            delivered=False,
            status_code=status_code,
            attempts=self.attempts,
            detail=last_error,
            alert_count=len(alerts),
        )
