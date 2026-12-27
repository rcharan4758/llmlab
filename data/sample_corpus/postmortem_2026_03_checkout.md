---
title: Postmortem - Checkout Latency March 2026
acl: engineering
---
# Summary
On March 14, 2026 checkout latency rose sharply and the incident lasted 47 minutes. The action owner is the Orders team.

# Root cause
Connection pool exhaustion in orders-db. A config change reduced the maximum connections from 200 to 20.

# Fix and follow-ups
The maximum was restored to 200. A new alert fires when pool saturation exceeds 80 percent.
