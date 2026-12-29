---
name: find-cost-spikes
description: Find unusual jumps in AI spending in Revenium over the last 24 hours, 7 days or 30 days, show which provider, model, customer, API key or agent caused them, and spot new sources of cost. Use when someone asks why costs went up, whether anything looks unusual, or to check for cost spikes or anomalies.
---

# Find cost spikes

## 1. Pick the period and the smallest change worth reporting

Use the period the user asked about:

| The user asks about | period |
|---|---|
| the last 24 hours | `TWENTY_FOUR_HOURS` |
| the last 7 days | `SEVEN_DAYS` |
| the last 30 days | `THIRTY_DAYS` |

If they named no period, ask which one they want.

The threshold is the smallest change in dollars worth reporting. If the user gave one, put that number in place of AMOUNT in the call below, as a plain number without a dollar sign. If they did not, ask whether they want to hide changes below some amount. If they have no preference, leave `min_impact_threshold` and `min_new_entity_threshold` out of the call, and the tool uses its own minimum.

## 2. Look for spikes

For the last 24 hours, call `get_business_analytics` with:

```json
{"action": "analyze_cost_anomalies", "period": "TWENTY_FOUR_HOURS", "min_impact_threshold": AMOUNT, "sensitivity": "normal", "include_dimensions": ["providers", "models", "customers", "api_keys", "agents"]}
```

For the last 7 or 30 days, call `get_business_analytics` with these arguments, putting THIRTY_DAYS in place of SEVEN_DAYS for 30 days. They also look for sources of cost that started during the period:

```json
{"action": "analyze_cost_anomalies", "period": "SEVEN_DAYS", "min_impact_threshold": AMOUNT, "sensitivity": "normal", "detect_new_entities": true, "min_new_entity_threshold": AMOUNT, "include_dimensions": ["providers", "models", "customers", "api_keys", "agents"]}
```

## 3. Answer

- For each spike: when it happened, how large it was in dollars, and which provider, model, customer, API key or agent it came from.
- For 7 or 30 days: the new sources of cost, with the date each one first cost money.
- If no spike was found, say so plainly and name the threshold that was used. Say this only for the dimensions the result says were checked.
- Name every dimension the result says was not checked, partly checked, partly read or not read, and give its reason.
- Use only figures the result contains.

## 4. Offer the next step

Offer to look closer at what caused the largest spike. Use the period from step 1 in place of SEVEN_DAYS in both calls below. For a model, call `get_business_analytics` with:

```json
{"action": "get_model_costs", "period": "SEVEN_DAYS", "group": "TOTAL"}
```

For an agent, call `get_business_analytics` with:

```json
{"action": "get_agent_costs", "period": "SEVEN_DAYS", "group": "TOTAL"}
```

Then offer to set an alert so the next spike is caught early, with this server's set-spend-alert skill. Do not create an alert from this skill.
