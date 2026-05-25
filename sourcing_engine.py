from __future__ import annotations

import io
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable
from urllib.parse import urlsplit, urlunsplit

import requests
from pypdf import PdfReader


GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
SERPAPI_ENDPOINT = "https://serpapi.com/search.json"
APOLLO_PEOPLE_MATCH_ENDPOINT = "https://api.apollo.io/api/v1/people/match"

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4}(?!\w)"
)

COMMON_TECH_SKILLS = [
    "python",
    "java",
    "javascript",
    "typescript",
    "react",
    "angular",
    "node",
    "django",
    "flask",
    "fastapi",
    "aws",
    "azure",
    "gcp",
    "kubernetes",
    "docker",
    "sql",
    "postgres",
    "mysql",
    "mongodb",
    "spark",
    "airflow",
    "machine learning",
    "data science",
    "devops",
    "salesforce",
    "sap",
    "qa",
    "selenium",
]

COMMON_TITLES = [
    "software engineer",
    "senior software engineer",
    "frontend engineer",
    "backend engineer",
    "full stack engineer",
    "data engineer",
    "data scientist",
    "machine learning engineer",
    "devops engineer",
    "cloud engineer",
    "qa engineer",
    "product manager",
    "project manager",
    "business analyst",
    "sales manager",
    "account executive",
    "recruiter",
]


class SourcingError(RuntimeError):
    """Raised when an upstream sourcing provider returns an unusable response."""


@dataclass
class SearchStrategy:
    job_titles: list[str] = field(default_factory=list)
    must_have_skills: list[str] = field(default_factory=list)
    location_terms: list[str] = field(default_factory=list)
    negative_terms: list[str] = field(default_factory=lambda: ["jobs", "hiring", "resume", "sample"])
    xray_query: str = ""
    search_queries: list[str] = field(default_factory=list)
    reasoning: str = ""

    def normalized(self, fallback_location: str) -> "SearchStrategy":
        self.job_titles = _unique_nonempty(self.job_titles)[:5]
        self.must_have_skills = _unique_nonempty(self.must_have_skills)[:8]
        self.location_terms = _unique_nonempty(self.location_terms or [fallback_location])[:8]
        self.negative_terms = _unique_nonempty(self.negative_terms)[:10]
        if not self.xray_query:
            self.xray_query = compose_xray_query(self)
        self.search_queries = _unique_nonempty(self.search_queries or [self.xray_query])
        return self


@dataclass
class Candidate:
    name: str
    linkedin_url: str
    headline: str = ""
    source_title: str = ""
    source_snippet: str = ""
    source_position: int | None = None
    source_query: str = ""
    public_email: str = ""
    public_phone: str = ""
    apollo_email: str = ""
    apollo_phone: str = ""
    apollo_title: str = ""
    apollo_organization: str = ""
    apollo_city: str = ""
    apollo_country: str = ""
    apollo_status: str = "not_enriched"
    match_score: int = 0
    match_reason: str = ""

    def to_row(self) -> dict[str, Any]:
        return asdict(self)


def extract_pdf_text(file_bytes: bytes) -> str:
    """Extract readable text from a PDF upload."""
    if not file_bytes:
        raise ValueError("The uploaded PDF is empty.")

    reader = PdfReader(io.BytesIO(file_bytes))
    text_parts: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            text_parts.append(text.strip())

    text = "\n\n".join(text_parts).strip()
    if not text:
        raise ValueError("No selectable text was found in the PDF. Try a text-based JD PDF.")
    return text


def generate_search_strategy(
    jd_text: str,
    location: str,
    gemini_api_key: str | None,
    model: str = DEFAULT_GEMINI_MODEL,
    radius_km: int = 30,
) -> SearchStrategy:
    if not jd_text.strip():
        raise ValueError("JD text is required.")
    if not location.strip():
        raise ValueError("Location is required.")

    if not gemini_api_key:
        return fallback_strategy(jd_text, location)

    prompt = f"""
You are a technical sourcing analyst. Analyze the job description and location, then produce search inputs.

Return valid JSON only, matching this shape:
{{
  "job_titles": ["Title 1", "Title 2"],
  "must_have_skills": ["skill 1", "skill 2", "skill 3"],
  "location_terms": ["{location}", "nearby commercial hub 1", "nearby commercial hub 2"],
  "negative_terms": ["jobs", "hiring", "resume"],
  "reasoning": "short explanation"
}}

Rules:
- Pick 2 to 4 role titles a recruiter would actually search for.
- Pick 3 to 6 hard skills or domain terms that matter most.
- Include the provided location and nearby commercial hubs/towns within about {radius_km} km.
- Do not invent contact details.
- Do not include markdown.

Location: {location}

Job description:
{jd_text[:12000]}
""".strip()

    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.15,
            "response_mime_type": "application/json",
        },
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": gemini_api_key,
    }

    url = GEMINI_ENDPOINT.format(model=model)
    response = requests.post(url, headers=headers, json=payload, timeout=45)
    if response.status_code >= 400:
        raise SourcingError(f"Gemini returned {response.status_code}: {_short_response(response)}")

    data = response.json()
    text = _extract_gemini_text(data)
    strategy_data = _loads_json_object(text)
    strategy = SearchStrategy(
        job_titles=strategy_data.get("job_titles", []),
        must_have_skills=strategy_data.get("must_have_skills", []),
        location_terms=strategy_data.get("location_terms", []),
        negative_terms=strategy_data.get("negative_terms", []),
        reasoning=strategy_data.get("reasoning", ""),
    ).normalized(location)
    strategy.xray_query = compose_xray_query(strategy)
    strategy.search_queries = build_query_variants(strategy)
    return strategy


def fallback_strategy(jd_text: str, location: str) -> SearchStrategy:
    text_lower = jd_text.lower()
    titles = [title.title() for title in COMMON_TITLES if title in text_lower]
    skills = [skill for skill in COMMON_TECH_SKILLS if skill in text_lower]

    if not titles:
        titles = _titles_from_first_lines(jd_text)
    if not titles:
        titles = ["Software Engineer"]

    strategy = SearchStrategy(
        job_titles=titles[:4],
        must_have_skills=skills[:6],
        location_terms=[location],
        reasoning="Built with local heuristics because no Gemini key was provided.",
    ).normalized(location)
    strategy.xray_query = compose_xray_query(strategy)
    strategy.search_queries = build_query_variants(strategy)
    return strategy


def compose_xray_query(strategy: SearchStrategy) -> str:
    title_part = _or_group(strategy.job_titles)
    location_part = _or_group(strategy.location_terms)
    skill_part = _or_group(strategy.must_have_skills[:4])
    negative_part = _negative_query(strategy.negative_terms)

    parts = ["site:linkedin.com/in/"]
    if title_part:
        parts.append(title_part)
    if location_part:
        parts.append(location_part)
    if skill_part:
        parts.append(skill_part)
    if negative_part:
        parts.append(negative_part)
    return " ".join(parts)


def build_query_variants(strategy: SearchStrategy, max_variants: int = 12) -> list[str]:
    """Create diversified X-Ray searches so one JD can produce a larger candidate pool."""
    titles = _unique_nonempty(strategy.job_titles) or ["Software Engineer"]
    skills = _unique_nonempty(strategy.must_have_skills)
    locations = _unique_nonempty(strategy.location_terms)
    negative_part = _negative_query(strategy.negative_terms)

    queries: list[str] = [compose_xray_query(strategy)]

    title_group = _or_group(titles[:4])
    location_group = _or_group(locations[:5])
    skill_group = _or_group(skills[:4])

    if title_group and location_group:
        queries.append(_join_query_parts(["site:linkedin.com/in/", title_group, location_group, negative_part]))
    if title_group and skill_group:
        queries.append(_join_query_parts(["site:linkedin.com/in/", title_group, skill_group, negative_part]))

    for title in titles[:4]:
        for location in locations[:4] or [""]:
            queries.append(
                _join_query_parts(
                    [
                        "site:linkedin.com/in/",
                        _quoted(title),
                        _quoted(location),
                        _or_group(skills[:3]),
                        negative_part,
                    ]
                )
            )

    for title in titles[:4]:
        queries.append(
            _join_query_parts(
                [
                    "site:linkedin.com/in/",
                    _quoted(title),
                    location_group,
                    negative_part,
                ]
            )
        )

    for title in titles[:3]:
        for skill in skills[:5]:
            queries.append(
                _join_query_parts(
                    [
                        "site:linkedin.com/in/",
                        _quoted(title),
                        _quoted(skill),
                        location_group,
                        negative_part,
                    ]
                )
            )

    for location in locations[:5]:
        queries.append(
            _join_query_parts(
                [
                    "site:linkedin.com/in/",
                    title_group,
                    _quoted(location),
                    negative_part,
                ]
            )
        )

    return _unique_nonempty(queries)[:max(1, max_variants)]


def search_linkedin_profile_pool(
    strategy: SearchStrategy,
    serpapi_key: str,
    target_count: int = 60,
    max_queries: int = 12,
    pages_per_query: int = 1,
    results_per_page: int = 50,
) -> list[Candidate]:
    """Run multiple X-Ray variants and return a deduped LinkedIn profile pool."""
    target_count = max(10, min(target_count, 100))
    max_queries = max(1, min(max_queries, 20))
    pages_per_query = max(1, min(pages_per_query, 3))
    results_per_page = max(10, min(results_per_page, 100))

    queries = build_query_variants(strategy, max_queries)
    strategy.search_queries = queries

    seen: set[str] = set()
    pool: list[Candidate] = []
    pool_target = min(120, max(target_count, int(target_count * 1.35)))

    for query in queries:
        candidates = search_linkedin_profiles(
            search_query=query,
            serpapi_key=serpapi_key,
            pages=pages_per_query,
            results_per_page=results_per_page,
        )
        for candidate in candidates:
            key = candidate.linkedin_url.lower().rstrip("/")
            if not key or key in seen:
                continue
            candidate.source_query = query
            seen.add(key)
            pool.append(candidate)

        if len(pool) >= pool_target:
            break

    return pool


def search_linkedin_profiles(
    search_query: str,
    serpapi_key: str,
    pages: int = 2,
    results_per_page: int = 50,
) -> list[Candidate]:
    if not serpapi_key:
        raise ValueError("SerpApi key is required for profile discovery.")

    candidates: list[Candidate] = []
    pages = max(1, min(pages, 5))
    results_per_page = max(10, min(results_per_page, 100))

    for page in range(pages):
        params = {
            "engine": "google",
            "q": search_query,
            "num": results_per_page,
            "start": page * results_per_page,
            "api_key": serpapi_key,
        }
        response = requests.get(SERPAPI_ENDPOINT, params=params, timeout=45)
        if response.status_code >= 400:
            raise SourcingError(f"SerpApi returned {response.status_code}: {_short_response(response)}")

        data = response.json()
        organic_results = data.get("organic_results") or []
        if not organic_results:
            break

        for result in organic_results:
            link = result.get("link") or ""
            if not _looks_like_linkedin_profile(link):
                continue

            title = result.get("title") or ""
            snippet = result.get("snippet") or ""
            public_emails, public_phones = extract_contacts(f"{title}\n{snippet}")
            candidates.append(
                Candidate(
                    name=clean_name_from_title(title),
                    linkedin_url=clean_linkedin_url(link),
                    headline=snippet,
                    source_title=title,
                    source_snippet=snippet,
                    source_position=result.get("position"),
                    public_email=", ".join(public_emails),
                    public_phone=", ".join(public_phones),
                )
            )

    return dedupe_candidates(candidates)


def enrich_candidates_with_apollo(
    candidates: list[Candidate],
    apollo_api_key: str | None,
    reveal_personal_emails: bool = False,
    reveal_phone_number: bool = False,
    webhook_url: str | None = None,
    max_enrich: int = 50,
    delay_seconds: float = 0.25,
) -> list[Candidate]:
    if not apollo_api_key:
        for candidate in candidates:
            candidate.apollo_status = "skipped_missing_key"
        return candidates

    if reveal_phone_number and not webhook_url:
        raise ValueError("Apollo phone reveal requires a public HTTPS webhook URL.")

    max_enrich = max(0, min(max_enrich, len(candidates)))
    enriched: list[Candidate] = []

    for index, candidate in enumerate(candidates):
        if index >= max_enrich:
            candidate.apollo_status = "skipped_limit"
            enriched.append(candidate)
            continue

        payload: dict[str, Any] = {
            "name": candidate.name,
            "linkedin_url": candidate.linkedin_url,
        }
        if reveal_personal_emails:
            payload["reveal_personal_emails"] = "true"
        if reveal_phone_number:
            payload["reveal_phone_number"] = "true"
            payload["webhook_url"] = webhook_url

        try:
            response = _apollo_people_match(apollo_api_key, payload)
            candidate.apollo_status = f"http_{response.status_code}"
            if response.status_code == 200:
                _apply_apollo_response(candidate, response.json())
            elif response.status_code == 429:
                candidate.apollo_status = "rate_limited"
            elif response.status_code == 401:
                candidate.apollo_status = "unauthorized"
            else:
                candidate.apollo_status = f"error_{response.status_code}"
        except requests.RequestException as exc:
            candidate.apollo_status = f"request_error: {exc.__class__.__name__}"
        except ValueError:
            candidate.apollo_status = "invalid_json"

        enriched.append(candidate)
        time.sleep(delay_seconds)

    return enriched


def score_candidates(candidates: list[Candidate], strategy: SearchStrategy) -> list[Candidate]:
    title_terms = [term.lower() for term in strategy.job_titles]
    skill_terms = [term.lower() for term in strategy.must_have_skills]
    location_terms = [term.lower() for term in strategy.location_terms]

    for candidate in candidates:
        haystack = " ".join(
            [
                candidate.name,
                candidate.headline,
                candidate.source_title,
                candidate.source_snippet,
                candidate.apollo_title,
                candidate.apollo_organization,
                candidate.apollo_city,
                candidate.apollo_country,
            ]
        ).lower()

        score = 0
        reasons: list[str] = []
        if any(term and term in haystack for term in title_terms):
            score += 45
            reasons.append("title")
        matched_skills = [term for term in skill_terms if term and term in haystack]
        if matched_skills:
            score += min(35, 10 * len(matched_skills))
            reasons.append("skills")
        if any(term and term in haystack for term in location_terms):
            score += 20
            reasons.append("location")

        candidate.match_score = min(score, 100)
        candidate.match_reason = ", ".join(reasons) or "weak text match"

    return sorted(candidates, key=lambda item: item.match_score, reverse=True)


def extract_contacts(text: str) -> tuple[list[str], list[str]]:
    emails = sorted(set(match.group(0) for match in EMAIL_RE.finditer(text or "")))
    raw_phones = [match.group(0) for match in PHONE_RE.finditer(text or "")]
    phones = sorted(set(_normalize_phone(phone) for phone in raw_phones if _is_plausible_phone(phone)))
    return emails, phones


def dedupe_candidates(candidates: Iterable[Candidate]) -> list[Candidate]:
    seen: set[str] = set()
    deduped: list[Candidate] = []
    for candidate in candidates:
        key = candidate.linkedin_url.lower().rstrip("/")
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return deduped


def candidates_to_rows(candidates: Iterable[Candidate]) -> list[dict[str, Any]]:
    return [candidate.to_row() for candidate in candidates]


def clean_linkedin_url(url: str) -> str:
    raw_url = url.strip()
    if raw_url.startswith("www."):
        raw_url = f"https://{raw_url}"
    split = urlsplit(raw_url)
    if not split.netloc and split.path.startswith("linkedin.com/"):
        split = urlsplit(f"https://{split.path}")
    path = split.path.rstrip("/")
    return urlunsplit((split.scheme or "https", split.netloc.lower(), path, "", ""))


def clean_name_from_title(title: str) -> str:
    title = re.sub(r"\s*\|\s*LinkedIn.*$", "", title or "", flags=re.IGNORECASE)
    title = re.sub(r"\s*-\s*LinkedIn.*$", "", title, flags=re.IGNORECASE)
    title = re.split(r"\s[-|]\s", title)[0]
    cleaned = re.sub(r"\s+", " ", title).strip(" -|")
    return cleaned or "Unknown"


def _apply_apollo_response(candidate: Candidate, data: dict[str, Any]) -> None:
    person = data.get("person") or data.get("contact") or {}
    if not person:
        candidate.apollo_status = "not_found"
        return

    candidate.apollo_status = "matched"
    candidate.apollo_email = _first_present(
        person.get("email"),
        person.get("personal_email"),
        person.get("work_email"),
        _first_from_list(person.get("personal_emails")),
        _first_from_list(person.get("email_addresses")),
    )
    candidate.apollo_phone = _first_present(
        person.get("phone_number"),
        person.get("mobile_phone"),
        person.get("work_phone"),
        person.get("sanitized_phone"),
        _first_phone_from_list(person.get("phone_numbers")),
    )
    candidate.apollo_title = person.get("title") or ""
    organization = person.get("organization") or {}
    candidate.apollo_organization = (
        person.get("organization_name")
        or organization.get("name")
        or person.get("account", {}).get("name", "")
        or ""
    )
    candidate.apollo_city = person.get("city") or ""
    candidate.apollo_country = person.get("country") or ""


def _apollo_people_match(api_key: str, payload: dict[str, Any]) -> requests.Response:
    bearer_headers = {
        "accept": "application/json",
        "content-type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    response = requests.post(
        APOLLO_PEOPLE_MATCH_ENDPOINT,
        headers=bearer_headers,
        params=payload,
        timeout=35,
    )
    if response.status_code != 401:
        return response

    legacy_headers = {
        "accept": "application/json",
        "content-type": "application/json",
        "x-api-key": api_key,
    }
    return requests.post(
        APOLLO_PEOPLE_MATCH_ENDPOINT,
        headers=legacy_headers,
        params=payload,
        timeout=35,
    )


def _extract_gemini_text(data: dict[str, Any]) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        raise SourcingError("Gemini returned no candidates.")

    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise SourcingError("Gemini returned an empty response.")
    return text


def _loads_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\s*```$", "", stripped)

    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if not match:
            raise SourcingError("Gemini response was not JSON.")
        data = json.loads(match.group(0))

    if not isinstance(data, dict):
        raise SourcingError("Gemini response JSON was not an object.")
    return data


def _looks_like_linkedin_profile(url: str) -> bool:
    lowered = url.lower()
    blocked = ["/pulse/", "/posts/", "/company/", "/jobs/", "/learning/", "/school/"]
    return "linkedin.com/in/" in lowered and not any(part in lowered for part in blocked)


def _or_group(values: Iterable[str]) -> str:
    terms = _unique_nonempty(values)
    if not terms:
        return ""
    return "(" + " OR ".join(f'"{term}"' for term in terms) + ")"


def _quoted(value: str) -> str:
    value = str(value).strip()
    return f'"{value}"' if value else ""


def _negative_query(values: Iterable[str]) -> str:
    return " ".join(f"-{_quoted(term)}" if " " in term else f"-{term}" for term in _unique_nonempty(values))


def _join_query_parts(values: Iterable[str]) -> str:
    return " ".join(str(value).strip() for value in values if str(value).strip())


def _unique_nonempty(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for value in values or []:
        item = str(value).strip()
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(item)
    return cleaned


def _titles_from_first_lines(jd_text: str) -> list[str]:
    lines = [line.strip(" :-|") for line in jd_text.splitlines()[:12] if line.strip()]
    titles: list[str] = []
    for line in lines:
        if len(line) > 80:
            continue
        if re.search(r"\b(role|title|position|opening)\b", line, flags=re.IGNORECASE):
            possible = re.sub(r"(?i)\b(job\s*)?(role|title|position|opening)\b", "", line)
            possible = possible.strip(" :-|")
            if possible:
                titles.append(possible.title())
        elif any(word in line.lower() for word in ["engineer", "manager", "developer", "analyst", "scientist"]):
            titles.append(line.title())
    return _unique_nonempty(titles)


def _normalize_phone(phone: str) -> str:
    return re.sub(r"\s+", " ", phone.strip())


def _is_plausible_phone(phone: str) -> bool:
    digits = re.sub(r"\D", "", phone)
    return 8 <= len(digits) <= 15


def _first_present(*values: Any) -> str:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _first_from_list(values: Any) -> str:
    if not isinstance(values, list):
        return ""
    for item in values:
        if isinstance(item, str) and item.strip():
            return item.strip()
        if isinstance(item, dict):
            value = _first_present(item.get("email"), item.get("value"))
            if value:
                return value
    return ""


def _first_phone_from_list(values: Any) -> str:
    if not isinstance(values, list):
        return ""
    for item in values:
        if isinstance(item, str) and item.strip():
            return item.strip()
        if isinstance(item, dict):
            value = _first_present(
                item.get("raw_number"),
                item.get("sanitized_number"),
                item.get("number"),
                item.get("value"),
            )
            if value:
                return value
    return ""


def _short_response(response: requests.Response) -> str:
    return response.text[:350].replace("\n", " ")
