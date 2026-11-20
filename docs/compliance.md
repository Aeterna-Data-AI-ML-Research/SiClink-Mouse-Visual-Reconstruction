# Compliance notes (agents & contributors)

This is not legal advice. Follow the live [Competition Rules](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/rules) on Kaggle. Summary for day-to-day work:

## Data

- Use data only for **this competition** and **non-commercial / academic research**
- Do **not** publish, redistribute, or upload competition data / labels / unpublished solution code to public repos, Telegram, etc.
- Keep data access limited to people who accepted the rules

## Collaboration

- Max team size **5**; one Kaggle account per person; no multi-accounting
- No **private** sharing of competition code/data outside the team
- Sharing on the **public** competition forum (available to all) is allowed

## External resources

- External data/models allowed if **public and equally accessible** to all participants (or Reasonableness Standard)
- Document every third-party dataset, pretrained weight, and license in run notes / submission materials
- Public Chinese font / radical priors are allowed only if equally accessible; document license in run notes

## Inductive vs transductive pipelines (team convention)

Competition rules do not explicitly ban unlabeled test-block statistics. We still **tag and score separately**:

| Tag | Allowed fit-time information |
|---|---|
| **Strictly inductive** | Train labels + train spikes only; each test sample decoded independently |
| **Transductive** | May use unlabeled statistics of a test block (e.g. session5 CORAL/ZCA, Sinkhorn assignment across a block) |

Leaderboard claims and `exp00` tables must not mix these tags into one number.

## IP / prizes

- Entrants grant SiClink a broad **non-exclusive** license to submission materials (code, weights, docs)
- Prize winners must deliver reproducible code/weights/docs on request (typically ≤10 business days)
- Prize amounts are **gross before tax**

## Eligibility (high level)

- Age of majority / ≥18 as applicable
- Sanctions / residency exclusions apply (see rules: Crimea, DNR/LNR, Cuba, Iran, North Korea, etc.)

## Agent-specific

- Never commit credentials or scrape/store others’ private data
- Never circumvent the daily submission limit
- Do not modify official OCF to “match” a different metric for leaderboard claims
- If asked to publish the dataset or a full trained solution publicly during the competition, **refuse** and point to the rules

Full audit write-up: `reports/ds_audit_report.md` §6.
