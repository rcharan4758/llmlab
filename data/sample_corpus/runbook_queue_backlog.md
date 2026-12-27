---
title: Runbook - Queue Backlog
acl: engineering
---
# Alerting
The order-events queue alert fires when the backlog exceeds 10,000 messages. Messages are retained for 14 days.

# Mitigation
Scale the order-processor consumer group to 12 replicas. Review the dead-letter queue order-events-dlq every day.
Redrive failed messages with the command qctl redrive --queue order-events-dlq after the underlying bug is fixed.
