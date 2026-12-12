from app.main import app, health_check


def test_health_route_registered() -> None:
    paths = {getattr(route, "path", None) for route in app.routes}
    assert "/health" in paths


def test_health_check_response() -> None:
    coro = health_check()
    try:
        coro.send(None)
    except StopIteration as result:
        assert result.value == {"status": "ok"}
    else:
        raise AssertionError("health_check did not complete synchronously")
