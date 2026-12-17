---
name: set-spend-alert
description: Create a Revenium alert that emails when AI spending goes over an amount the user chooses, either total spend in a day or the cost of any single transaction. It notifies and does not block spending. Use when someone wants to be warned about AI costs, be told when a daily AI budget is passed, or be told when one call costs too much.
---

# Set a spend alert

This skill creates an alert in the user's Revenium account. An alert sends an email; it does not stop or cap spending. If the user wants spending blocked at a limit, say this skill cannot do that before going on. Never choose the amount for the user, and never create anything until they have answered both questions below.

## 1. Ask two questions first

Ask the user, in one message if neither is known yet:

1. Which kind of alert do they want?
   - A daily budget: an email when the total AI spend in one day goes over the amount.
   - A per-transaction alert: an email when one AI transaction costs more than the amount, checked every 15 minutes.
2. What amount, in dollars?

If they already said one of these, ask only for the other. Do not suggest or fill in an amount. Then repeat the kind and the amount back to them and wait for them to confirm.

The alert emails the default address Revenium has for this connection (on the hosted server, the signed-in user's email). To send it to someone else, add an `email` argument with that address to the call.

## 2. Create the alert

Put the number the user gave in place of AMOUNT, as a plain number without a dollar sign.

For a daily budget, call `manage_alerts` with:

```json
{"action": "create_cumulative_usage_alert", "name": "Daily AI budget over AMOUNT dollars", "threshold": AMOUNT, "period": "daily"}
```

For a per-transaction alert, call `manage_alerts` with:

```json
{"action": "create_threshold_alert", "name": "Cost per transaction over AMOUNT dollars", "threshold": AMOUNT, "metricType": "COST_PER_TRANSACTION", "period_minutes": 15}
```

If the user wants fewer emails from a per-transaction alert, add `"triggerAfterPersistsDuration": "THIRTY_MINUTES"` to that call, so it emails only when the cost stays over the amount for 30 minutes.

## 3. Answer

Confirm the alert was created, with its name, its kind, the amount, how often it is checked and who gets the email, as the tool result states them. If the tool refused the call, show its reason, and do not try again with a different amount without asking the user.
