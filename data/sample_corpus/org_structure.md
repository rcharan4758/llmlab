---
title: Service Ownership and Dependencies
acl: all
---
# Service ownership
The Payments team owns the payment-gateway service.
The Orders team owns the orders-api service.
The Risk team owns the fraud-engine service.
The Platform team manages the orders-db database.

# Service dependencies
The payment-gateway service depends on the fraud-engine service.
The orders-api service depends on the payment-gateway service.
The orders-api service uses the orders-db database.
