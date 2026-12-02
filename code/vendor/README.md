# Vendored model sources

These are selected, unmodified upstream files fetched from immutable Git commits. The experiment wrappers live in `code/models.py`; do not patch the vendored files in place. Each repository's upstream `LICENSE` is retained beside its source.

| Source | Repository | Commit | Upstream location |
|---|---|---|---|
| DLinear | [cure-lab/LTSF-Linear](https://github.com/cure-lab/LTSF-Linear) | `0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6` | `models/DLinear.py` |
| PatchTST supervised | [yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST) | `204c21efe0b39603ad6e2ca640ef5896646ab1a9` | `PatchTST_supervised/models/PatchTST.py`, `PatchTST_supervised/layers/{PatchTST_backbone.py,PatchTST_layers.py,RevIN.py}` |

The upstream implementations are Apache-2.0 licensed; see the retained `LTSF-Linear/LICENSE` and `PatchTST/LICENSE`. `vendor-manifest.json` records upstream paths, immutable commits, byte counts, and SHA256 for each copied file. These files are implementation references bundled for reproducibility; the ETTh1/ETTh2 data remain separate and are not included here.
