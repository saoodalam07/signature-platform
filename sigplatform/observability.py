"""Logfire monitoring (MIT-licensed SDK). Active only when LOGFIRE_TOKEN is set (in deploy/aws/aws.env);
without a token everything runs as before and nothing is sent anywhere."""
import os

try:
    import logfire
except ImportError:          # package not installed: monitoring off
    logfire = None


def setup(service: str) -> bool:
    if logfire is None or not os.environ.get("LOGFIRE_TOKEN"):
        return False
    logfire.configure(service_name=service, environment=os.environ.get("APP_ENV", "aws"),
                      send_to_logfire="if-token-present", console=False)
    return True


def span(name, **attrs):
    """`with span("detect", pages=2):` -> timed step in Logfire (no-op when monitoring is off)."""
    if logfire is None or not os.environ.get("LOGFIRE_TOKEN"):
        import contextlib
        return contextlib.nullcontext()
    return logfire.span(name, **attrs)
