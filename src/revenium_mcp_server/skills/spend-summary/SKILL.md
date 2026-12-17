---
name: spend-summary
description: Summarize what the team spent on AI in Revenium over the last hour, 24 hours, 7 days or 30 days, and which providers, models, customers and agents cost the most. Use when someone asks what we spent, how much AI cost recently, where the money went, or which customers cost the most.
---

# Spend summary

Answer "what did we spend, and on what?" with Revenium's own figures.

## 1. Pick the period

Use the period the user asked about:

| The user asks about | period |
|---|---|
| the last hour | `HOUR` |
| the last 24 hours | `TWENTY_FOUR_HOURS` |
| the last 7 days | `SEVEN_DAYS` |
| the last 30 days | `THIRTY_DAYS` |

These are rolling windows that end now. If the user said "this week" or "this month", use the closest window and say which window the figures cover. If they named no period at all, ask which of the four they want before calling anything.

## 2. Get the summary

Call `get_business_analytics` with these arguments, putting the period from step 1 in place of SEVEN_DAYS:

```json
{"action": "get_cost_summary", "period": "SEVEN_DAYS", "group": "TOTAL"}
```

## 3. Add the customer breakdown when it is asked for

If the user wants to know which customers cost the most, or wants spend per customer, also call `get_business_analytics` with the same period:

```json
{"action": "get_customer_costs", "period": "SEVEN_DAYS", "group": "TOTAL"}
```

## 4. Answer

- Start with the total cost for the period, copied exactly as the result states it. Do not add up rows yourself and do not round the total.
- Then list the top providers, models, customers and agents the result names, with their costs.
- If the result says a part was not read, was read only in part, or that the total is partial, say so in plain words next to the figure it affects.
- Use only figures the result contains. An empty list means the result named no top contributors there, not that nothing was spent: repeat whatever the result says about missing or partial data for that list, and do not state that spend was zero unless the result says so.
