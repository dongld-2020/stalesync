# StaleSync — LaTeX project (manuscript for Knowledge-Based Systems)

## Build

Submission file (Elsevier class, needs `elsarticle.cls`):

```
pdflatex main
bibtex  main
pdflatex main
pdflatex main
```

`main_preview.tex` is the same manuscript on the standard `article` class; it exists only
so the text can be compiled where `elsarticle.cls` is not installed. `main_preview.pdf`
in this archive was produced from it (20 pages). The file to submit is `main.tex`.

## Files

| file | content |
|---|---|
| `main.tex` | submission file: class, preamble, author block, float setup |
| `abstract_body.tex` | abstract (shared by both build files) |
| `sec1_intro.tex` … `sec8_conclusion.tex` | the eight sections |
| `convergence_v3.tex` | assumptions, lemmas, theorem, corollary, remarks, proposition |
| `app_proofs.tex` | appendix with all proofs |
| `refs.bib` | 22 references |
| `figs/*.pdf` | the six figures, as vector PDF |
| `figs/fig_mechanism.tex` | TikZ source of Figure 2 (standalone; `pdflatex fig_mechanism`) |
| `mkfigs.py` | regenerates Figures 1 and 3–6 from the run logs |

## Figures

| figure | where | built from |
|---|---|---|
| 1 `fig_traffic` | Section 1 | FEMNIST and CIFAR-100 stage-2 runs, 3 seeds |
| 2 `fig_mechanism` | Section 3 | TikZ schematic |
| 3 `fig_cifar100` | Section 6.2 | CIFAR-100 stage-2 runs, 3 seeds |
| 4 `fig_mode` | Section 6.3 | downlink-mode ablation, 3 seeds (+ Table 1 row for the stamps arm) |
| 5 `fig_theory` | Section 6.3 | bandwidth-ratio and `K_d` ablations, seed 42 |
| 6 `fig_fairness` | Section 7 | CIFAR-100 stage-2 runs, 3 seeds |

`mkfigs.py` takes the directory holding `ab/runs/...` and `s2/runs/...`:

```
python3 mkfigs.py /path/to/logs figs
```

It prints the numbers it plotted, so every value in a figure can be checked against the
tables.

## Open item

`\res{...}` marks a number still to be filled in: the QSGD-with-bucketing robustness
check for the QAFeL baseline (Section 5, Section 7). Three runs; deferred until a
reviewer asks for it.
