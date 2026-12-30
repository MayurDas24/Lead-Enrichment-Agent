"""Resilient page fetching with headless Chromium.

`fetch` never raises for a web problem: every outcome is a `FetchResult` with a typed
status. Bot walls are reported, not circumvented.
"""

import asyncio
import logging
import random
import re
from dataclasses import dataclass
from types import TracebackType
from typing import Protocol, Self

import httpx
from playwright.async_api import Browser, BrowserContext, Page, Playwright, Route, async_playwright
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeout

from lead_agent.schemas import FetchStatus

log = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/140.0.0.0 Safari/537.36 LeadEnrichmentAgent/1.0"
)
_BLOCKED_RESOURCES = {"image", "media", "font"}
_RETRYABLE_HTTP = {408, 425, 429, 500, 502, 503, 504}
_CHALLENGE = re.compile(
    r"just a moment\.\.\.|attention required! \| cloudflare|cf-chl-|/cdn-cgi/challenge-platform/h/|"
    r"verify(ing)? (that )?you are (a )?human|px-captcha|captcha-delivery\.com|"
    r"access denied.{0,200}reference #",
    re.I | re.S,
)
_SOFT_404 = re.compile(r"^\W*(404|page not found|not found)\b|\b404\b.*not found", re.I)


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: FetchStatus
    http_status: int | None = None
    html: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is FetchStatus.OK


class Fetcher(Protocol):
    async def fetch(self, url: str) -> FetchResult: ...
    async def get_text(self, url: str) -> str: ...


def classify_response(
    http_status: int | None, html: str, title: str, text_length: int
) -> FetchStatus:
    """Turn a rendered response into a typed outcome."""
    # Challenge markers can appear in ordinary pages' scripts, so they only count when
    # the page also failed or has almost no content.
    failed = http_status is not None and http_status >= 400
    if (failed or text_length < 600) and _CHALLENGE.search(f"{title}\n{html[:200_000]}"):
        return FetchStatus.BLOCKED
    if http_status in {401, 403, 429}:
        return FetchStatus.BLOCKED
    if http_status in {404, 410} or _SOFT_404.search(title):
        return FetchStatus.NOT_FOUND
    if failed:
        return FetchStatus.HTTP_ERROR
    return FetchStatus.OK if text_length >= 40 else FetchStatus.EMPTY


class BrowserFetcher:
    """One Chromium instance shared by every domain; one isolated context per page."""

    def __init__(self, timeout_s: float = 25, retries: int = 2, max_tabs: int = 4) -> None:
        self._timeout_ms = timeout_s * 1000
        self._retries = retries
        self._tabs = asyncio.Semaphore(max_tabs)
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._launch_lock = asyncio.Lock()
        self._http = httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=min(timeout_s, 15)
        )

    async def __aenter__(self) -> Self:
        self._playwright = await async_playwright().start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._http.aclose()
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()

    async def _context(self) -> BrowserContext:
        """Return a fresh context, relaunching Chromium if it has crashed."""
        async with self._launch_lock:
            if self._browser is None or not self._browser.is_connected():
                assert self._playwright is not None, "use 'async with BrowserFetcher()'"
                self._browser = await self._playwright.chromium.launch(headless=True)
            return await self._browser.new_context(user_agent=USER_AGENT, locale="en-US")

    async def get_text(self, url: str) -> str:
        """Plain HTTP GET for robots.txt and sitemaps. Returns '' on any failure."""
        try:
            response = await self._http.get(url)
            return response.text if response.status_code == 200 else ""
        except (httpx.HTTPError, httpx.InvalidURL):
            return ""

    async def fetch(self, url: str) -> FetchResult:
        result = FetchResult(url, url, FetchStatus.NETWORK_ERROR, error="not attempted")
        for attempt in range(self._retries + 1):
            result, retry_after = await self._attempt(url)
            retryable = (
                result.status in {FetchStatus.TIMEOUT, FetchStatus.NETWORK_ERROR}
                or result.http_status in _RETRYABLE_HTTP
            )
            if not retryable or attempt == self._retries:
                break
            delay = min(retry_after or 1.5 * 2**attempt + random.random(), 20)
            log.info("retrying %s in %.1fs (%s)", url, delay, result.status)
            await asyncio.sleep(delay)
        if result.status in {FetchStatus.TIMEOUT, FetchStatus.NETWORK_ERROR}:
            return await self._http_fallback(url, result)
        return result

    async def _attempt(self, url: str) -> tuple[FetchResult, float | None]:
        context: BrowserContext | None = None
        async with self._tabs:
            try:
                context = await self._context()
                context.set_default_timeout(self._timeout_ms)
                await context.route("**/*", _skip_heavy_assets)
                page = await context.new_page()
                response = await page.goto(url, wait_until="domcontentloaded")
                if response is None or response.ok:  # error pages need no hydration time
                    await _settle(page)
                html = await page.content()
                text = await page.evaluate("document.body ? document.body.innerText : ''")
                http_status = response.status if response else None
                status = classify_response(http_status, html, await page.title(), len(text.strip()))
                retry_header = response.headers.get("retry-after", "") if response else ""
                retry_after = float(retry_header) if retry_header.isdigit() else None
                error = None if status is FetchStatus.OK else f"HTTP {http_status}: {status}"
                return FetchResult(url, page.url, status, http_status, html, error), retry_after
            except PlaywrightTimeout:
                message = f"timed out after {self._timeout_ms / 1000:.0f}s"
                return FetchResult(url, url, FetchStatus.TIMEOUT, error=message), None
            except PlaywrightError as exc:
                message = exc.message.splitlines()[0][:200]
                return FetchResult(url, url, FetchStatus.NETWORK_ERROR, error=message), None
            finally:
                if context:
                    try:
                        await context.close()
                    except PlaywrightError:
                        log.debug("context already closed for %s", url)

    async def _http_fallback(self, url: str, failed: FetchResult) -> FetchResult:
        """If Chromium cannot load a page, server-rendered HTML may still be reachable."""
        try:
            response = await self._http.get(url)
        except (httpx.HTTPError, httpx.InvalidURL):
            return failed
        html = response.text
        title = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
        text = re.sub(r"<(script|style)\b.*?</\1>|<[^>]+>", " ", html, flags=re.I | re.S)
        status = classify_response(
            response.status_code, html, title.group(1) if title else "", len(text.strip())
        )
        error = None if status is FetchStatus.OK else f"HTTP {response.status_code}: {status}"
        return FetchResult(url, str(response.url), status, response.status_code, html, error)


async def _skip_heavy_assets(route: Route) -> None:
    if route.request.resource_type in _BLOCKED_RESOURCES:
        await route.abort()
    else:
        await route.continue_()


async def _settle(page: Page, max_wait_s: float = 8) -> None:
    """Wait for client-side rendering: scroll for lazy content until text stops growing.

    'networkidle' is avoided because analytics and websockets keep many sites busy forever.
    """
    previous, stable = -1, 0
    for _ in range(int(max_wait_s / 0.5)):
        length = await page.evaluate(
            "() => { window.scrollBy(0, window.innerHeight * 3);"
            " return document.body ? document.body.innerText.length : 0; }"
        )
        stable = stable + 1 if length == previous else 0
        # A near-empty page may still be hydrating, so it has to stay unchanged for longer.
        if stable >= (2 if length > 200 else 6):
            return
        previous = length
        await page.wait_for_timeout(500)
