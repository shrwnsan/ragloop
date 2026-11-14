# ADR 0001: License ragloop under Apache-2.0

Status: accepted, 2026-11-14

## Context

ragloop is an autonomous tuning harness for RAG retrieval configurations. Before the first public release it needs a license that decides how vendors, teams, and competitors can use it. The candidates were a permissive license (MIT or Apache-2.0) and a copyleft license (AGPL-3.0).

The tool evaluates retrieval quality and keeps every experiment in an auditable ledger. Its difference from existing evaluation tools is the mandatory isolation re-test: no improvement is claimed unless the candidate wins a second, order-alternated pass against the baseline.

## Decision

Apache-2.0.

## Reasons

Adoption wins over restriction here. ragloop wants to run inside companies that are uneasy about AGPL clause 13, and it wants search vendors to embed it in their own evaluation workflows. A permissive license costs the project little because its advantage is not code secrecy.

Ecosystem precedent points the same way. promptfoo ships MIT, DeepEval and RAGAS ship Apache-2.0. Nothing about ragloop's method needs copyleft protection; the interesting part is the methodology, and a license does not stop a competitor from reimplementing a methodology.

The durable advantage is benchmark leadership and the isolation discipline itself. The project wins by being the tool whose claimed improvements hold up on re-measurement, which is earned by publishing ledgers and reproducible runs, not enforced by license terms.

## Consequences

Anyone can use, modify, and sell ragloop-derived tooling, including in proprietary forks. The project keeps no legal lever against closed forks. In exchange, adoption friction stays low, corporate contributions stay simple, and the explicit patent grant in Apache-2.0 protects users who implement the isolation gate themselves.
