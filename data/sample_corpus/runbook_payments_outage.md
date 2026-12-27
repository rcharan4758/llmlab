---
title: Runbook - Payments Outage
acl: engineering
---
# Severity
Declare a Severity 1 incident when the payment success rate drops below 95 percent for 5 minutes.

# Response steps
Page the Payments on-call engineer through the PagerDuty service payments-primary. Check the payment-gateway dashboard first.
Roll back the last deploy with the command deployctl rollback payment-gateway. Coordinate in the Slack channel #inc-payments.

# Communication
Update the public status page within 15 minutes of declaring the incident. Post a customer-facing summary after resolution.
