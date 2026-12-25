---
status: current
updated: 2026-10-02
---
# Webhooks

Webhooks are available on the Business and Enterprise plans.

## Events

You can subscribe to these events: invoice.created, invoice.paid, invoice.overdue, payment.failed and customer.created.

## Endpoint requirements

The endpoint must use HTTPS and must return a 2xx status code within 10 seconds.

## Signatures

Each request carries an X-Orchard-Signature header. It contains the HMAC-SHA256 hex digest of the raw request body, computed with your endpoint's signing secret. Compare it using a constant-time comparison. The X-Orchard-Timestamp header holds the send time. Reject requests where the timestamp is older than 5 minutes.

## Retries

If your endpoint does not return 2xx within 10 seconds, we retry up to 5 times, waiting 1 minute, 5 minutes, 30 minutes, 2 hours and 12 hours before the successive retries. After the fifth failed retry the delivery is marked as failed. A failed delivery can be replayed manually from Settings > Developers > Webhooks for 7 days.

## Disabled endpoints

An endpoint that fails 50 consecutive deliveries is disabled, and the account owner is notified by email. Delivery order is not guaranteed.
