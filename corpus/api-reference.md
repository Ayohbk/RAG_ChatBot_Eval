---
status: current
updated: 2026-10-02
---
# API reference (v2)

The Orchard Ledger API is available on the Business and Enterprise plans.

## Base URL and versioning

The base URL is https://api.orchardledger.example/v2. Version 1 of the API was retired on 2026-03-31 and no longer responds.

## Authentication

Create an API key in Settings > Developers > API keys. Send it in the Authorization header as "Bearer" followed by the key. A key is shown only once, when it is created. If you lose it, revoke it and create a new one. Each account can have up to 10 active keys.

## Rate limits

The Business plan allows 100 requests per minute per API key. The Enterprise plan allows 1,000 requests per minute per API key. When you exceed the limit, the API returns HTTP 429 with a Retry-After header that gives the number of seconds to wait.

## Pagination

List endpoints return 50 items per page by default. Set the limit parameter to request up to 200 items. To fetch the next page, pass the next_cursor value from the response in the cursor parameter.

## Errors

- 401: the key is invalid or revoked.
- 403: the plan does not include API access.
- 404: the resource was not found.
- 422: validation error, with details per field.
- 429: rate limit exceeded.
- 5xx: server error. It is safe to retry with backoff.

## Idempotency

POST requests accept an Idempotency-Key header. Keys are remembered for 24 hours.
