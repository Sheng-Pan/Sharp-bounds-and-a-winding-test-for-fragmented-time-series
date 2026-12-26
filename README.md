# Replication Code

Requires Python 3.12. Install dependencies with:

```shell
python -m pip install -r requirements.txt
```

## Figures and Tables

| Output | Command |
| --- | --- |
| Main Figures 2–3; Tables S1, S3–S6, S8 | `python reproduce.py study1 --work run-study1` |
| Main Table 1 (Panels A–B), Figure 4A; Tables S12–S13 | `python reproduce.py bird --work run-bird` |
| Main Table 1 (Panel C), Figure 4B; Table S14 | `python reproduce.py flagella --work run-flagella` |
| Table S2 | `python code/study1_common_sample.py` |
| Table S7 | `python code/study2_reference_cover.py` |
| Table S9 | `python audit/markov2/replay.py` and `python audit/markov2/table.py` |
| Tables S10–S11; Figure S4 | `python reproduce.py study5-sensitivity --work run-study5-sensitivity` |
| Table S15 | `python reproduce.py lag-projection --work run-lag-projection` |
| Tables S16–S17 | `python reproduce.py pilot-costs --work run-pilot-costs` |
| Remark S1 (stationary-flow example) | `python audit/stationary_disc/verify_disc.py` |

## Data

- **Hummingbirds (`bird`):** Automatically downloads Read et al. (2016) from Dryad (`10.5061/dryad.j77h6`). For offline runs, pass `--cache PATH` to `Data.zip`.
- **Human sperm flagella (`flagella`):** Runs offline from bundled `results/flagellar_winding/distal_angles.npz` (derived from Hernández-Herrera et al., 2026, Zenodo `10.5281/zenodo.15299846`, CC BY 4.0). To rebuild from raw coordinates, pass `--cache PATH_TO_ZIP`.
