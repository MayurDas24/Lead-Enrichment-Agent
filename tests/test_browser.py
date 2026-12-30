"""Real Chromium against a local server that misbehaves in the ways the web does."""

import threading
import time
from collections import Counter
from collections.abc import AsyncIterator, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lead_agent.browser import BrowserFetcher
from lead_agent.schemas import FetchStatus

TEXT = "Plenty of readable text for a real page. " * 10
ROUTES: dict[str, tuple[int, str]] = {
    "/ok": (200, f"<title>Fine</title><p>{TEXT}</p>"),
    "/js": (200, "<div id=root></div><script>setTimeout(() => {root.innerText = "
                 f"'Rendered by JavaScript. {TEXT}'}}, 900)</script>"),
    "/missing": (404, "<title>404</title><p>Nope</p>"),
    "/soft404": (200, f"<title>Page not found</title><p>{TEXT}</p>"),
    "/challenge": (403, "<title>Just a moment...</title><p>Checking your browser</p>"),
    "/empty": (200, "<title>x</title>"),
}  # fmt: skip


@pytest.fixture(scope="module")
def server() -> Iterator[tuple[str, Counter[str]]]:
    hits: Counter[str] = Counter()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits[self.path] += 1
            if self.path == "/hang":
                time.sleep(4)
            status, body = ROUTES.get(self.path, (200, f"<p>{TEXT}</p>"))
            if self.path == "/flaky" and hits[self.path] == 1:
                status, body = 503, "<p>busy</p>"
            try:
                self.send_response(status)
                self.send_header("content-type", "text/html")
                self.end_headers()
                self.wfile.write(body.encode())
            except OSError:
                pass  # the client gave up, as intended

        def log_message(self, *args: object) -> None: ...

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}", hits
    http.shutdown()
    http.server_close()


@pytest.fixture
async def fetcher() -> AsyncIterator[BrowserFetcher]:
    async with BrowserFetcher(timeout_s=2, retries=1) as instance:
        yield instance


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/ok", FetchStatus.OK),
        ("/js", FetchStatus.OK),
        ("/missing", FetchStatus.NOT_FOUND),
        ("/soft404", FetchStatus.NOT_FOUND),
        ("/challenge", FetchStatus.BLOCKED),
        ("/empty", FetchStatus.EMPTY),
        ("/hang", FetchStatus.TIMEOUT),
        ("/flaky", FetchStatus.OK),
    ],
)
async def test_outcomes(server, fetcher: BrowserFetcher, path: str, status: FetchStatus) -> None:  # type: ignore[no-untyped-def]
    base, hits = server
    result = await fetcher.fetch(base + path)
    assert result.status is status
    if path == "/js":
        assert "Rendered by JavaScript" in result.html.split("</script>")[0]
    if path in {"/missing", "/challenge"}:
        assert hits[path] == 1  # permanent failures are not hammered
    if path == "/flaky":
        assert hits[path] == 2


async def test_unreachable_host_is_reported(fetcher: BrowserFetcher) -> None:
    assert (await fetcher.fetch("http://127.0.0.1:9/")).status is FetchStatus.NETWORK_ERROR


async def test_recovers_after_browser_crash(server, fetcher: BrowserFetcher) -> None:  # type: ignore[no-untyped-def]
    base, _ = server
    assert (await fetcher.fetch(f"{base}/ok")).ok
    assert fetcher._browser is not None
    await fetcher._browser.close()
    assert (await fetcher.fetch(f"{base}/ok")).ok
