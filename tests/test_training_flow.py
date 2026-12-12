from __future__ import annotations

from io import BytesIO
from urllib.error import HTTPError

from flows import training_flow


class CapturingLogger:
    def __init__(self):
        self.messages: list[str] = []

    def info(self, message, *args):
        self.messages.append(message % args if args else message)

    def warning(self, message, *args):
        self.messages.append(message % args if args else message)


class FakeWebhookResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


def test_notification_is_skipped_without_webhook(monkeypatch):
    logger = CapturingLogger()
    monkeypatch.setattr(training_flow, "DISCORD_WEBHOOK_URL", "")
    monkeypatch.setattr(training_flow, "get_run_logger", lambda: logger)

    assert training_flow.send_notification("succeeded", "saved") is False
    assert any("skipped" in message.lower() for message in logger.messages)


def test_notification_posts_discord_compatible_payload(monkeypatch):
    logger = CapturingLogger()
    captured: dict[str, object] = {}

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["url"] = request.full_url
        captured["data"] = request.data
        captured["timeout"] = timeout
        return FakeWebhookResponse()

    monkeypatch.setattr(training_flow, "DISCORD_WEBHOOK_URL", "https://example.test/hook")
    monkeypatch.setattr(training_flow, "get_run_logger", lambda: logger)
    monkeypatch.setattr(training_flow, "urlopen", fake_urlopen)

    assert training_flow.send_notification("succeeded", "saved") is True
    assert captured["url"] == "https://example.test/hook"
    assert b'"content"' in captured["data"]
    assert captured["timeout"] == 10
    assert captured["request"].get_header("User-agent") == (
        "MessPred/1.0 (semester-project webhook notifier)"
    )


def test_notification_failure_is_logged_without_raising(monkeypatch):
    logger = CapturingLogger()

    def failed_urlopen(request, timeout):
        raise OSError("network unavailable")

    monkeypatch.setattr(training_flow, "DISCORD_WEBHOOK_URL", "https://example.test/hook")
    monkeypatch.setattr(training_flow, "get_run_logger", lambda: logger)
    monkeypatch.setattr(training_flow, "urlopen", failed_urlopen)

    assert training_flow.send_notification("failed", "training failed") is False
    assert any("failed" in message.lower() for message in logger.messages)


def test_malformed_notification_url_is_logged_without_raising(monkeypatch):
    logger = CapturingLogger()
    monkeypatch.setattr(training_flow, "DISCORD_WEBHOOK_URL", "[https://example.test/hook]")
    monkeypatch.setattr(training_flow, "get_run_logger", lambda: logger)

    assert training_flow.send_notification("succeeded", "saved") is False
    assert any("failed" in message.lower() for message in logger.messages)


def test_discord_rejection_logs_its_safe_response_body(monkeypatch):
    logger = CapturingLogger()

    def rejected_urlopen(request, timeout):
        raise HTTPError(
            request.full_url,
            403,
            "Forbidden",
            hdrs=None,
            fp=BytesIO(b'{"message":"Invalid Webhook Token","code":50027}'),
        )

    monkeypatch.setattr(training_flow, "DISCORD_WEBHOOK_URL", "https://example.test/hook")
    monkeypatch.setattr(training_flow, "get_run_logger", lambda: logger)
    monkeypatch.setattr(training_flow, "urlopen", rejected_urlopen)

    assert training_flow.send_notification("succeeded", "saved") is False
    assert any("Invalid Webhook Token" in message for message in logger.messages)
