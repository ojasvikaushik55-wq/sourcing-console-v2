# Sourcing Console

A Python Streamlit app that turns a JD PDF and target location into a recruiter sourcing run:

1. Extracts JD text from an uploaded PDF.
2. Uses Gemini to create a location-aware LinkedIn X-Ray search strategy.
3. Uses SerpApi to run multiple public Google X-Ray searches for LinkedIn profile URLs.
4. Extracts any public emails or phone numbers already present in result titles/snippets.
5. Uses Apollo People Enrichment to enrich profile details, emails, and phones where your Apollo plan allows it.
6. Scores candidates and exports the results as CSV.

The app does not log in to LinkedIn or scrape LinkedIn profile pages directly.

The default run is tuned for roughly 50-60 profiles per JD upload by searching multiple title, skill, and location query variants, then deduping and scoring the result pool.

## Finding More Profiles

Use the sidebar controls:

- `Target profiles`: final number of rows to return. Keep this around `60` for balanced speed and relevance.
- `Query variants`: number of X-Ray searches to run. Increase this if you only get 10-20 profiles.
- `Pages per query`: keep this at `1` first. Increase to `2` only for hard searches because it uses more SerpApi credits.
- `Results per page`: `50` is a good default.
- `Apollo enrich limit`: set this equal to or above your target profile count if you want all visible rows enriched.

Example for 50-60 profiles:

```text
Target profiles: 60
Query variants: 12
Pages per query: 1
Results per page: 50
Apollo enrich limit: 60
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_key
SERPAPI_KEY=your_key
APOLLO_API_KEY=your_key
GEMINI_MODEL=gemini-2.5-flash
APOLLO_WEBHOOK_URL=
```

Then run:

```powershell
streamlit run app.py
```

Open the local URL Streamlit prints, usually `http://localhost:8501`.

On Windows, you can also run the helper script:

```powershell
.\run_app.ps1
```

## Apollo Phone Reveal

Apollo's phone reveal is asynchronous and requires a public HTTPS webhook URL. If you enable phone reveal without a webhook, the app will stop before calling Apollo.

If you leave phone reveal off, the app still returns:

- Public phone numbers found in SerpApi result text, if any.
- Apollo profile details.
- Apollo emails when available and permitted by your Apollo plan/settings.

## Security Notes

Do not hard-code API keys in source files. Use `.env`, Streamlit secrets, or the sidebar inputs.

If any keys were pasted into chat or committed anywhere public, rotate them before using this app.

## API References

- Gemini `generateContent`: https://ai.google.dev/gemini-api/docs
- SerpApi Google Search API: https://serpapi.com/search-api
- Apollo People Enrichment: https://docs.apollo.io/reference/people-enrichment
