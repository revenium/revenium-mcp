---
name: spend-report
description: Write an AI spend report from Revenium for a month or other dates, with total spend and the top five models, providers, departments and agents by cost, each compared with the period before, as a CSV table, a slide outline or a JSON lines feed for a BI tool. Use when someone asks for a spend report, a monthly AI cost report, a report for finance, engineering or the board, or AI cost data to load into a spreadsheet or BI tool.
---

# Spend report

Build a report someone can hand on, with Revenium's own figures. This skill only reads data and changes nothing.

## 1. Ask what is missing

The report needs three things. Ask for the ones the user has not given, in one message, before calling anything:

1. The period, for example last month, October, the third quarter or the last 30 days.
2. Who will read it: finance, engineering or the board.
3. The format:
   - a spreadsheet table (CSV)
   - a slide outline (markdown, one heading per slide)
   - a BI feed (JSON lines, one line per row)

## 2. Work out the dates

Every call reads whole days, from a first day to a last day, both included. Work out two date ranges from today's date:

| The user asks for | Report period | Comparison period |
|---|---|---|
| last month, or a month by name | the first to the last day of that month | the first to the last day of the month before it |
| this month | the first day of this month to today | the same number of days, ending the day before the report period starts |
| the last 7, 30 or 90 days | that many days, ending yesterday | the same number of days, ending the day before the report period starts |
| a quarter, a week or any other dates | those days | the same number of days, ending the day before the report period starts |

A period that ends today is not over yet, and the report must say so. A period cannot end after today or be longer than a year; if the user asks for that, ask for a shorter one.

## 3. Read the figures

Make each call below twice: first with the report period's first and last day in place of 2026-11-01 and 2026-11-30, then with the comparison period's. That is ten calls, plus one more for each further page an answer names, all of them reads.

For the total spend, call `get_business_analytics` with:

```json
{"action": "get_cost_summary", "start_date": "2026-11-01", "end_date": "2026-11-30", "group": "TOTAL"}
```

For the cost per model, call `get_business_analytics` with:

```json
{"action": "get_model_costs", "start_date": "2026-11-01", "end_date": "2026-11-30", "group": "TOTAL"}
```

For the cost per provider, call `get_business_analytics` with:

```json
{"action": "get_provider_costs", "start_date": "2026-11-01", "end_date": "2026-11-30", "group": "TOTAL"}
```

For the cost per department, call `get_business_analytics` with:

```json
{"action": "get_department_costs", "start_date": "2026-11-01", "end_date": "2026-11-30", "group": "TOTAL", "size": 100}
```

If the department answer names a next page, read it too, with the same arguments and `page` set to the number the answer gives, before picking the top five.

For the cost per agent, call `get_business_analytics` with:

```json
{"action": "get_agent_costs", "start_date": "2026-11-01", "end_date": "2026-11-30", "group": "TOTAL"}
```

The agent answer holds 100 agents a page. If one of the report period's top five agents is missing from the comparison period's answer and that answer names a next page, read the comparison period's next pages the same way, with `page`, until the agent is found or no page is left.

## 4. Pick the rows and the change

- Total spend: the Total Cost the summary states, for each period.
- Top five rows: from the report period's answers. Models, providers and agents come ranked by cost, largest first: take the first five. Departments are not ranked: rank them by their own cost (the figure for "this department only", not the one with sub-departments added), largest first. That own cost is also the figure to report as the department's cost and, from the comparison period's answer, as its previous cost; do not use the figure with sub-departments added anywhere in the report. "No department assigned" counts as a row. If a breakdown has fewer than five rows, show the ones it has.
- Previous cost: for each row, the cost of the same name in the comparison period's answer. If that answer is complete and does not list the name, say "not in the comparison period", never 0. If that answer carries one of the warnings in step 5, or its call failed, the name may be missing only because it was not read: say "not read for the comparison period" instead. Either way the previous cost is unknown.
- Copy every cost exactly as the answer states it. Do not round it, do not add rows up and do not work out a total the answers do not state. Each breakdown comes from its own report, so the four breakdowns need not add up to the total: do not adjust them.
- Change: the only figure you work out. It is the cost minus the previous cost, and that difference as a percentage of the previous cost, to one decimal place. Leave the percentage out when the previous cost is 0 or unknown, and the whole change out when the previous cost is unknown. For the total, leave the change and the percentage out when either period's total is partial or missing: a partial total would read as a drop in spend. Always show the two costs next to the change, and say once in the report that the changes were worked out from the two periods' figures.

## 5. Carry every warning

Repeat each of these in the report, in plain words, saying which breakdown and which period it is about:

- A line that contains "Incomplete: the platform holds" (it may be printed in italics). The read stopped before the platform's last page of rows, so that breakdown leaves some spend out.
- Any note in an answer about what its figures leave out, for example coding-assistant calls that are not counted or department rows that omit calls naming no person. Without it a reader takes a narrower figure for all AI spend.
- In the total: "partial", "not read", "Parts Read Incompletely" or "Parts Not Read". The total is partial or missing.
- In the department answer: a department setup of NO_DEPARTMENTS, NO_ASSIGNMENTS or DATA_NOT_LOADED. Spend is not grouped by department yet; it does not mean nothing was spent.
- A call that was refused or failed. Say which breakdown and period is missing and why, and show the rest.

An empty list means the answer named no rows, not that nothing was spent. Do not state that spend was zero unless the answer says so.

## 6. Write the report

The figures are the same for every reader; only the order and the wording change. For finance, lead with the total and the departments. For engineering, lead with the models, providers and agents. For the board, lead with the total and the largest changes, in short sentences.

Always name the report period and the comparison period by their dates. Write a period as its first and last day joined by a slash, for example 2026-11-01/2026-11-30.

### Spreadsheet table (CSV)

A header line, then one line for the total and one line per breakdown row:

```csv
period,breakdown,name,cost,previous_cost,change,change_percent
```

- `breakdown` is total, model, provider, department or agent. The total's name is "All AI spend".
- `cost`, `previous_cost` and `change` are plain numbers in dollars, without a dollar sign or thousands separators. `change_percent` is a plain number without a percent sign, for example 12.3. Leave a cell empty when the figure is unknown or left out.
- Put a name that contains a comma, a double quote or a line break in double quotes, and double every double quote inside it.
- If a name starts with =, +, -, @, a tab or a carriage return, put a single quote in front of it, so a spreadsheet does not read it as a formula.

Under the table, outside it, write "Data notes:" followed by the comparison period, that the changes were worked out from the two periods' figures, and every warning from step 5. Keep them out of the table so the file still opens as a spreadsheet.

### Slide outline (markdown)

One heading per slide, each followed by short bullet points:

1. AI spend report: the report period, the comparison period and the reader.
2. Total spend: the total for both periods and the change.
3. Top models.
4. Top providers.
5. Top departments.
6. Top agents.
7. Data notes: that the changes were worked out from the two periods' figures, and every warning from step 5.

On slides 3 to 6, give each of the top five rows its name, cost, previous cost and change. Order slides 3 to 6 for the reader, as above.

### BI feed (JSON lines)

One line per breakdown row shown in the report, and nothing else: no header and no total line. Each line is one JSON object with exactly these five keys, in this order. This sample shows the shape only:

```jsonl
{"period": "2026-11-01/2026-11-30", "breakdown": "model", "name": "MODEL NAME", "cost": 0, "previous_cost": null}
```

- `period` is the report period.
- `breakdown` is model, provider, department or agent.
- `name` is the row's name as the answer gives it.
- `cost` is the report period's cost and `previous_cost` the comparison period's, as plain numbers in dollars. `previous_cost` is null when the comparison period's answer does not list the name.

Put the feed alone in one code block, so it can be saved as a .jsonl file. After it, outside it, write "Data notes:" followed by the comparison period, the total spend for both periods, and every warning from step 5.
