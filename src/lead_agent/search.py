"""Optional web search used to find LinkedIn profiles that are not on the company site."""

import logging
import re
import unicodedata
from dataclasses import dataclass

import httpx

from lead_agent.cleaner import normalise_linkedin
from lead_agent.config import Settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchHit:
    url: str
    title: str
    snippet: str


class SearchError(Exception):
    pass


def fold(text: str) -> str:
    """Casefold and strip accents and punctuation for tolerant name comparison."""
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()
    return " ".join(re.sub(r"[^\w]+", " ", plain).split())


def slug_matches(profile_url: str, name: str) -> bool:
    """True for /in/ada-li-46179937 or /in/adali when the name is 'Ada Li'."""
    slug = profile_url.rsplit("/", 1)[1]
    bare = re.sub(r"-[0-9a-f]*\d[0-9a-f]*$", "", slug).replace("-", "")
    return bool(bare) and bare == fold(name).replace(" ", "")


def pick_profile(hits: list[SearchHit], name: str, company: str) -> str | None:
    """Accept a profile only if the hit identifies both the person and the company.

    The person may be identified by the result heading or by the profile address, because
    LinkedIn shortens some display names ("Jordan D" at /in/jordandearsley).
    """
    name_tokens = fold(name).split()
    if len(name_tokens) < 2:
        return None
    for hit in hits:
        profile = normalise_linkedin(hit.url)
        if not profile or profile[0] != "in":
            continue
        # Some engines return the URL as the title; the snippet then opens with the name.
        heading = hit.snippet[:80] if hit.title.startswith("http") else hit.title
        named = set(name_tokens) <= set(fold(heading).split()) or slug_matches(profile[1], name)
        evidence = f" {fold(f'{heading} {hit.snippet}')} "
        if named and f" {fold(company)} " in evidence:
            return profile[1]
    return None


class LinkedInFinder:
    def __init__(self, tavily_key: str | None = None, serpapi_key: str | None = None) -> None:
        self._tavily_key = tavily_key
        self._serpapi_key = serpapi_key
        self._http = httpx.AsyncClient(timeout=20)

    @classmethod
    def from_settings(cls, settings: Settings) -> "LinkedInFinder | None":
        tavily, serpapi = settings.tavily_api_key, settings.serpapi_api_key
        if not tavily and not serpapi:
            return None
        return cls(
            tavily.get_secret_value() if tavily else None,
            serpapi.get_secret_value() if serpapi else None,
        )

    async def find(self, name: str, company: str) -> str | None:
        return pick_profile(await self._search(f'"{name}" {company} LinkedIn'), name, company)

    async def _search(self, query: str) -> list[SearchHit]:
        try:
            if self._tavily_key:
                response = await self._http.post(
                    "https://api.tavily.com/search",
                    headers={"Authorization": f"Bearer {self._tavily_key}"},
                    json={
                        "query": query,
                        "max_results": 5,
                        "include_domains": ["linkedin.com"],
                    },
                )
                response.raise_for_status()
                rows, url_key, snippet_key = response.json().get("results", []), "url", "content"
            else:
                response = await self._http.get(
                    "https://serpapi.com/search.json",
                    params={
                        "engine": "google",
                        "q": f"{query} site:linkedin.com/in",
                        "api_key": self._serpapi_key or "",
                    },
                )
                response.raise_for_status()
                rows = response.json().get("organic_results", [])
                url_key, snippet_key = "link", "snippet"
        except httpx.HTTPStatusError as exc:
            # str(exc) contains the request URL, which would leak the SerpAPI key.
            raise SearchError(f"search HTTP {exc.response.status_code}") from None
        except (httpx.HTTPError, ValueError) as exc:
            raise SearchError(f"search failed: {type(exc).__name__}") from None
        return [
            SearchHit(r.get(url_key) or "", r.get("title") or "", r.get(snippet_key) or "")
            for r in rows
        ]

    async def aclose(self) -> None:
        await self._http.aclose()
