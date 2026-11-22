# ScClink sync status (2026-11-21)

## Pack compiler: DONE

`scripts/build_gm_notebook_pack.py` wrote `docs/gm_notebook_pack/01`–`05` (+ `manifest.json`).
Numbers extracted from repo metrics/docs; `exp04` folds recovered verbatim into `runs/exp05_inductive/forensic_exp04.json`.
`ALLOW_KAGGLE_SUBMIT` unchanged (`False`).

## Gemini Mac upload: BLOCKED (needs 1 DnD)

- **Add sources → Attach** opens **Drive / paste URL** search — not a local file picker.
- **Drop files here** has no AX action (drag-only).
- Staged upload folder (exactly 5 MD packs): `/tmp/scclink_gm_pack_upload`
- Canonical paths: `/Volumes/pics/kaggle/SiClink/Untitled/docs/gm_notebook_pack/0[1-5]_*.md`
- See `UPLOAD_TO_SCCLINK.md`.

## Prune: PENDING (after packs ACTIVE)

Do not delete conflicting chats until the 5 packs show as sources:
1. `List every source currently attached…`
2. `Abort A40 Packaging and Diagnose STA Collapse`
3. Optionally older Setup / Exp05 / Grandmaster Prompt Fix threads

## Canary: PENDING

Run in a **fresh** ScClink chat after upload+prune (prompt in user task Step 3).

## Optional URLs to Attach (paste)

- `/overview`
- `/overview/evaluation`
- `/rules`
