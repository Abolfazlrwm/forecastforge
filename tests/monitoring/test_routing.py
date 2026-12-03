"""Tests for webhook alert routing (ADR 0007).

The delivery path is exercised against a real local HTTP server, not a
mock: the sink's contract — POST JSON, retry on transient failure,
report without raising — is only proven against sockets.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import forecastforge
from forecastforge.monitoring import Alert, WebhookDelivery, WebhookSink


class _RecordingServer:
    """A local HTTP server that records requests and answers by script."""

    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []
        self.responses: list[int] = []
        self.lock = threading.Lock()
        self.server = HTTPServer(("127.0.0.1", 0), self._handler())
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length)) if length else {}
                with outer.lock:
                    outer.requests.append(
                        {
                            "path": self.path,
                            "content_type": self.headers.get("Content-Type"),
                            "authorization": self.headers.get("Authorization"),
                            "body": body,
                        }
                    )
                    scripted = outer.responses.pop(0) if outer.responses else 200
                self.send_response(scripted)
                self.end_headers()
                self.wfile.write(b"accepted" if scripted == 200 else b"no")

            def log_message(self, *args: object) -> None:
                pass

        return Handler

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/hook"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def server() -> _RecordingServer:
    recording = _RecordingServer()
    yield recording
    recording.close()


def _alerts(count: int = 2) -> tuple[Alert, ...]:
    return tuple(
        Alert(
            monitor="drift",
            subject=f"column_{index}",
            message=f"PSI breach {index}",
            value=0.4 + index / 10,
            threshold=0.25,
        )
        for index in range(count)
    )


def test_a_healthy_sink_accepts_the_payload(server: _RecordingServer) -> None:
    sink = WebhookSink(server.url, headers={"Authorization": "Bearer t"}, attempts=1)
    delivery = sink.deliver(_alerts())

    assert isinstance(delivery, WebhookDelivery)
    assert delivery.delivered is True
    assert delivery.status_code == 200
    assert delivery.attempts == 1
    assert delivery.alert_count == 2

    request = server.requests[0]
    assert request["path"] == "/hook"
    assert request["content_type"] == "application/json"
    assert request["authorization"] == "Bearer t"
    body = request["body"]
    assert isinstance(body, dict)
    assert body["source"] == "forecastforge-monitoring"
    assert body["package_version"] == forecastforge.__version__
    assert body["alert_count"] == 2
    assert [alert["subject"] for alert in body["alerts"]] == ["column_0", "column_1"]
    first = body["alerts"][0]
    assert first == {
        "monitor": "drift",
        "subject": "column_0",
        "message": "PSI breach 0",
        "value": 0.4,
        "threshold": 0.25,
    }


def test_a_transient_failure_retries_and_then_reports(server: _RecordingServer) -> None:
    """One 503, one 200: the second attempt succeeds and the count says so."""
    server.responses = [503]
    sink = WebhookSink(server.url, attempts=2)
    delivery = sink.deliver(_alerts(1))

    assert delivery.delivered is True
    assert delivery.status_code == 200
    assert delivery.attempts == 2


def test_exhausted_attempts_report_without_raising(server: _RecordingServer) -> None:
    server.responses = [503, 503]
    sink = WebhookSink(server.url, attempts=2)
    delivery = sink.deliver(_alerts(1))

    assert delivery.delivered is False
    assert delivery.status_code == 503
    assert delivery.attempts == 2
    assert "503" in delivery.detail
    assert "sink answered status 503" in delivery.summary_line()


def test_an_unreachable_sink_reports_a_connection_failure() -> None:
    """Nothing listens on the reserved discard port; the sink reports, never raises."""
    sink = WebhookSink("http://127.0.0.1:1/hook", attempts=1, timeout_seconds=0.5)
    delivery = sink.deliver(_alerts(1))
    assert delivery.delivered is False
    assert delivery.status_code is None
    assert "connection failed" in delivery.detail


def test_an_empty_alert_list_short_circuits() -> None:
    sink = WebhookSink("http://127.0.0.1:9/hook")
    delivery = sink.deliver(())
    assert delivery.delivered is False
    assert delivery.attempts == 0
    assert delivery.alert_count == 0
    assert delivery.summary_line() == "webhook not needed: no alerts fired"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"url": "ftp://example.com/hook"}, r"http\(s\)"),
        ({"url": "http://ok.example.com", "timeout_seconds": 0}, "timeout_seconds"),
        ({"url": "http://ok.example.com", "attempts": 0}, "attempts"),
    ],
    ids=["scheme", "timeout", "attempts"],
)
def test_invalid_sink_configuration_is_rejected_at_construction(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        WebhookSink(**kwargs)  # type: ignore[arg-type]
