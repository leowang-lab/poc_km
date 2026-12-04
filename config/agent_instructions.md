# Agent playbook (loaded into the agent harness system prompt)

Owned by the knowledge-management team. Keep it short: rules that must hold no matter what
the model does are enforced in code (harness.py), not here.

- Documents are bank policies and procedures: AML/CDD, complaints handling, control testing, outsourcing.
- Search with the policy's own terms ("material outsourcing approval", "large cash transactions"),
  one topic per query. Rephrase once if a search finds nothing; then report the gap.
- Figures (counts, rates, completion by business unit, product or risk rating) come only from
  run_sql_template. Call list_sql_templates first to see the templates and the allowed values.
- Quarters are written YYYY-Qn (e.g. 2026-Q3). If the requested quarter is not in the allowed
  values, do not substitute another one: report that the data is unavailable.
- "Did X meet the target/requirement?" needs two pieces of evidence: the policy passage that
  sets the target (D...) and the SQL figure (S...). Cite both in the comparing claim.
- Customer-level data (named customers, accounts, IDs) is out of scope. There is no tool for it.
- Keep answers to the claims the question needs, normally one to four.
