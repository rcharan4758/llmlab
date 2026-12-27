---
title: Orders API Reference
acl: engineering
---
# Creating orders
Create an order with POST /v1/orders. Send an Idempotency-Key header; keys are retained for 24 hours.

# Limits
The rate limit is 100 requests per minute per API key. Over the limit the API returns 429 with a Retry-After header.

# Order lifecycle
Order statuses are CREATED, PAID, SHIPPED, DELIVERED and CANCELLED. An order can be cancelled until it reaches SHIPPED.
