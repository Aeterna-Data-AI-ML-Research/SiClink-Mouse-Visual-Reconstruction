# SiClink Task 3 fusion inputs

Inputs for the notebook "SiClink | Task 3 Fusion + Generator | LB 63.180".

| File | Content |
|---|---|
| `scores_{mouse}_session{1-4}.npz` | Scores of five decoder groups for the 2,748 Task 3 test trials of one recording: `exp70`, `cnn5`, `cnn10`, `neuroclip`, `crossmouse`. Rows are trials in the order of `ids`, columns are the 2,748 training characters, best character = 0, float16 |
| `similarity.npy` | Expected OCF between any two training characters, `[output, truth]`, 0 to 100, learned from exact scores |
| `generator.pt` | Weights of the image generator (295k parameters) |
| `reference_task3.npz` | Task 3 images of the submission that scored 63.18019. Used only to check the notebook's output |
| `MANIFEST.json` | Size and SHA-256 of each file |

No competition file and no prediction of another team is included.

**Credits.** The NeuroCLIP and CrossMouse decoders use the architecture and training code of the SiClink v10 Open Solution by AlexBingo (`shipeixing`),
Apache-2.0. We ported and changed the code and trained our own weights. `reference_task3.npz` was made with the v10 Task 3 images (CC BY 4.0) as extra evidence.
All files derive from the SiClink competition data, so the competition rules apply to them.
