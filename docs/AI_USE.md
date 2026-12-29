# AI use disclosure

The course allows AI tools for code if their use is disclosed. The authors remain responsible for the correctness of everything submitted. They have not yet read all of it: the "Reviewed by" column shows which files an author has read in full, and an empty cell means that no author has confirmed this yet.

## The notebook's written answers

The ideas in these answers are the authors' own. AI helped with the wording, as described below.

- **Cells 11, 18 and 35 (Sarthak):** Sarthak says that the content is his own and that he used an LLM only to restructure sentences. One part of cell 18, "Why the gradient has a plus sign", is by Ajay, who used an AI tool to refine its wording.
- **Cell 23 (Ajay):** Claude Code asked short questions and showed the code and facts needed, including the victim's and the SVM's predictions for the ten plotted images. Ajay wrote the replies and used an AI tool to refine their wording.
  Claude Code said which parts were right, explained one concept (what `torch.enable_grad()` does), joined Ajay's sentences in order, corrected spelling and grammar, and added short code labels.
- **Cells 28 and 45 (Ajay):** made in the same way: Claude Code asked questions and showed the facts, Ajay wrote the replies and used an AI tool to refine their wording. Claude Code said which parts were right, joined the replies in order and added short labels.
- **Both authors** could use `docs/NOTEBOOK_ANSWER_NOTES.md`, a list of facts and numbers compiled by AI. For cell 23 it also gives short reasons for two of the questions.

## The report

- **Sections 3.1, 3.5, 3.6 and 3.7 (Sarthak):** Sarthak says that the content is his own and that he used an LLM to restructure sentences. Claude drafted the facts and the first versions of 3.5 and 3.6, which he then reworded.
  Claude also made the review fixes in PR 10: corrected facts in 3.5, 3.6 and 3.7, and the M1 to M5 table put back into 3.7.
- **Abstract and sections 1, 2, 3.2, 3.3, 3.4, 4 and 5 (Ajay):** still Claude Code's draft, with facts that Claude Code corrected on 28 and 29 Dec. Ajay has not rewritten them.
- **Related work:** on 29 Dec Claude Code checked what section 1 says about Gorton and Lewis, Stevinson et al., Bereska et al. and Das et al. against the papers' abstracts only, not the full papers.

## The notebook's code exercises

The notebook's three implementation exercises were first left for the authors. On 24 Dec 2026 Ajay decided that Claude Code should write them, because the course assesses the project as a whole, and the course outline allows AI-written code when it is disclosed. They are listed in the table below.

## AI-assisted (Claude Code)

Each entry: file or function, date, what was AI-written, who reviewed it. "Copied from the notebook" means the code is the course's given code, moved into a module by the AI with only the networks turned into function arguments.

| File / function | Date | Notes | Reviewed by |
|---|---|---|---|
| Project docs and plan (`docs/`, `CLAUDE.md`, `prereg.md` draft) | 2026-12-23 | Drafted with Claude | |
| `src/diffusion.py` | 2026-12-23 | Copied from the notebook (schedule, `time_features`, `forward_noise`, `extract`, `gaussian_like`, `ddim`). AI-written: `ddim_differentiable` and the docstrings | Sarthak |
| `src/models.py` | 2026-12-23 | Notebook setup copied (data, split, `mlp`, SVM, eligible/dev/holdout, `get_batch`). AI-written: `find_code_cell`, `read_weights`, `load_network`, `load_data`, `NotebookSetup`, `load_all` | |
| `src/attacks.py` | 2026-12-23 | The three exercises, `targeted_pgd` and `log_prob_of` have their own row below. AI-written: `random_sign_perturbation` (placeholder, not an attack), `predict_v`, `predict_ref`. Copied from the notebook with networks as arguments: `diffusion_attack`, `defense_init`, `purify`, `evaluate_defense`, `attack_metrics` | Ajay, Sarthak |
| `src/activations.py` | 2026-12-23 | AI-written: `layer_width`, `get_activations`, `run_from_layer`, `collect` | |
| `src/sae.py` | 2026-12-23 | AI-written: `TopKSAE`, `train_sae`, `resample_dead`, `variance_explained`, `feature_frequency`, `dead_fraction`, `spliced_accuracy`, `save_sae`, `load_sae`, `checkpoint_path` | |
| `src/metrics.py` | 2026-12-23 | AI-written: `gini`, `breadth`, `selectivity`, `top_changed`, `interference`, `causal_recovery`, `sae_fidelity`, `superposition_score`, `participation_ratio`, `bootstrap_ci`, `bootstrap_diff_ci` | |
| `src/toy.py` | 2026-12-23 | AI-written: toy model of superposition (after Elhage et al. 2022), training, `gram`, `feature_norms`, `feature_dimensionality`, `features_per_dimension`, the interference attack (`attack_feature`, `vulnerability`), `seeds_mean_and_interval` | Sarthak |
| `src/victims.py` | 2026-12-23 | AI-written: `make_victim`, `train_victim` (including the adversarial-example hook, which calls `targeted_fgsm` / `targeted_pgd`), `accuracy`, `victim_name`, `save_victim`, `load_victim` | |
| `src/plotting.py` | 2026-12-23 | AI-written: shared figure style | |
| `experiments/toy_superposition.py` | 2026-12-23 | AI-written | Sarthak |
| `experiments/train_sae.py` | 2026-12-23 | AI-written | |
| `experiments/sae_features.py` | 2026-12-23 | AI-written | |
| `experiments/attack_features.py` | 2026-12-23 | AI-written. Calls `targeted_fgsm` / `diffusion_attack` for `--attack fgsm/diffusion` | |
| `experiments/train_victims.py` | 2026-12-23 | AI-written | |
| `experiments/victim_superposition.py` | 2026-12-23 | AI-written | |
| `experiments/adv_train.py` | 2026-12-23 | AI-written training script. The adversarial examples come only from `targeted_fgsm` / `targeted_pgd` | |
| `src/victims.py` CNN additions (`make_cnn`, `train_cnn`), `src/activations.py` CNN additions (`cnn_channel_vectors`, `cnn_run_from_channel_vectors`), `experiments/cnn_victim.py`, `configs/cnn.yaml` | 2026-12-23 | AI-written (stretch S1) | |
| `site/build.py` | 2026-12-23 | AI-written static feature browser (stretch S2) | |
| `study/app.py`, `study/README.md`, `study/items.csv` (header only) | 2026-12-23 | AI-written labelling app skeleton (stretch S3) | |
| `tests/` (all files, including those added or changed 24 to 26 Dec, e.g. `test_site.py`, `test_study.py`, `test_h4.py`, `test_hypotheses.py`, `test_human_study.py`) | 2026-12-23 to 2026-12-26 | AI-written | |
| `configs/*.yaml`, `Makefile`, `pyproject.toml` changes | 2026-12-23 | AI-written | |
| `docs/CODE_WALKTHROUGH.md`, `docs/MORNING_REPORT.md`, `prereg.md` (tidied draft), `results/*/README.md` (generated by the scripts) | 2026-12-23 | AI-written | |
| `targeted_fgsm`, `attack_predictor`, `defense_predictor` (notebook cells 13, 20, 32 and `src/attacks.py`), `targeted_pgd` and `log_prob_of` (`src/attacks.py`) | 2026-12-24 | AI-written at Ajay's request, following the notebook's equations line by line | Sarthak |
| Frozen settings (notebook cells 30, 37; `configs/features.yaml`, `configs/victims.yaml`) and `docs/FROZEN_SETTINGS.md` | 2026-12-24 | Chosen by AI from the dev sweeps with the notebook's rule, for Ajay to confirm | |
| `docs/NOTEBOOK_ANSWER_NOTES.md` (facts and numbers for the written answers, not the answers) | 2026-12-26 | AI-compiled | |
| Review fixes on 26 Dec: `configs/prereg_choices.yaml` and its check in `src/prereg.py`, the split-aware H5 figure, the published-items guard and key fingerprint in `make_study_items.py` / `human_study.py`, their tests | 2026-12-26 | AI-written | |
| Reliability study run and summary (`results/measure_reliability/`), choices 2, 5, 7 proposals in `docs/PREREG_DECISIONS.md` and `prereg.md`, `h4_secondary_measure` support | 2026-12-26 | AI-run and AI-drafted. Ajay settled the choices and the H4 and H5 status on 27 Dec; AI wrote those decisions and the holdout disclosure into `prereg.md` | |
| Reliability replication: `configs/measure_reliability_replicate.yaml`, `results/measure_reliability_replicate/`, the seed-pair change in `measure_reliability.summarise` | 2026-12-26 | AI-written and AI-run | |
| `experiments/toy_measure_check.py`, `tests/test_toy_measure_check.py`, `results/toy_measure_check/` | 2026-12-26 | AI-written | |
| `experiments/results_summary.py`, `tests/test_results_summary.py`, `make summary` | 2026-12-26 | AI-written | |
| Slide deck (Claude artifact, linked from `docs/PRESENTATION.md`) and its PDF copy `docs/SLIDES.pdf` | 2026-12-26 to 2026-12-29 | AI-drafted. PDF made by AI | |
| `study/INVITE.md` (annotator invitation draft), `make reproduce-dev` and `make study-items` | 2026-12-26 | AI-written | |
| `experiments/preflight.py`, `tests/test_preflight.py`, `make preflight` | 2026-12-26 | AI-written | |
| `experiments/manifold_check.py`, `tests/test_manifold.py`, `make manifold` | 2026-12-26 | AI-written | |
| Attack explorer in `site/build.py` (`attack_examples` and the page's attack view) | 2026-12-26 | AI-written | |
| `experiments/h5_fresh.py` and its tests (H5 on fresh seeds, guarded) | 2026-12-26 | AI-written | |
| `docs/PRESENTATION.md` (slide plan, speaker notes, likely questions) | 2026-12-26 | AI-drafted for the authors to rehearse with | |
| `experiments/robustness_checks.py`, `make robustness` | 2026-12-26 | AI-written | |
| `docs/REPORT_DRAFT.md` | 2026-12-26 | First version of the whole report drafted by Claude Code, including 3.5 (26 Dec, rewritten by Claude at Sarthak's request on 27 Dec). Sarthak replaced 3.1, 3.5, 3.6 and 3.7 with reworded versions on 28 to 29 Dec (PR 10). See "The report" above | |
| `results/study/` (human study results) | 2026-12-26 | Analysis run by AI with `experiments/human_study.py`. The labels are from three human annotators; AI also checked that each file came from the labelling page | |
| `experiments/report_figures.py`, `make figures`, the H4 secondary analysis and dashed fit in `experiments/h4_robustness.py`, the H1 primary-metric constant in `experiments/hypotheses.py` | 2026-12-26 | AI-written | |
| `experiments/cnn_attack_features.py`, `tests/test_cnn_features.py`, `make cnn-features` | 2026-12-26 | AI-written (CNN replication of H1-H3 on dev) | Sarthak |
| `experiments/make_study_items.py`, `study/label_template.html` / `study/label.html` (offline labelling page), the study item set, study README and tests | 2026-12-26 | AI-written | |
| `experiments/human_vs_features.py`, `tests/test_human_vs_features.py`, `make human-features`, `results/human_vs_features/` | 2026-12-27 | AI-written and AI-run (post hoc, dev only) | |
| `experiments/generality.py`, `experiments/generality_figure.py`, `experiments/cnn_generality.py`, `experiments/effective_features.py`, their tests and result pages | 2026-12-27 | AI-written; a second Claude agent reviewed the code and recomputed the main numbers; a separate agent then did the same for `cnn_generality.py` and checked the report's numbers | |
| MNIST study: `src/mnist.py` (`TinyUNet` and `ResBlock` adapted from the course's Diffusions notebook), `experiments/train_mnist.py`, `experiments/mnist_sae_choice.py`, `experiments/mnist_study.py`, `experiments/mnist_figure.py`, `configs/mnist.yaml`, `tests/test_mnist.py`, `prereg_mnist.md`, `results/mnist/` | 2026-12-27 | AI-written and AI-run (dev images only). Codex (OpenAI) reviewed the code and Antigravity (Google) reviewed the predictions file, and Codex checked the report's new numbers, all read-only; Claude checked and applied their findings | |
| `experiments/guidance_strength.py`, `tests/test_guidance_strength.py`, `results/guidance_strength/` | 2026-12-27 | AI-written and AI-run (dev images only, post hoc) | |
| `experiments/h5_sae_quality.py`, `results/h5_sae_quality/` | 2026-12-27 | AI-written and AI-run (post hoc); reviewed by Codex and Antigravity | |
| Holdout run of 27 Dec (`results/confirmatory/`, `results/h4/confirmatory/`, `results/figures/holdout/`) and the holdout text in the report, README, slides and rehearsal notes | 2026-12-27 | Run once by AI at Ajay's request with the pre-registered scripts; text AI-written for the authors to rewrite | |
| `results/platform_check/` (Mac vs Linux comparison and its README) | 2026-12-27 | AI-run and AI-written | |
| Notebook outputs (all code cells) and the 24 labels in cell 42 | 2026-12-28 | AI ran the notebook from top to bottom with the frozen settings and typed in the labels. Sarthak made the labels | |
| `docs/COMPLETE_GUIDE.html` (guide to the whole project for the authors) | 2026-12-27 | AI-written | |
| `docs/REHEARSAL.md` (reading order, line notes, mock questions), `docs/SUBMISSION_CHECKLIST.md` | 2026-12-27 | AI-written for the authors to prepare with | |
| `docs/DEV_RESULTS.md` | 2026-12-24 | AI-written summary of the dev results | |
| `experiments/h5_analysis.py`, `tests/test_h5.py`, `make adv-train` running PGD and H5 | 2026-12-24 | AI-written | |
| `docs/REVIEW_CHECKLIST.md`, `docs/PLAN.md` (re-baselined) | 2026-12-24 | AI-written | |
| `status/build.py`, `status/status.yaml`, `status/index.html` (generated), `tests/test_status.py`, `.github/workflows/checks.yml`, `.githooks/pre-commit` | 2026-12-24 | AI-written status page and CI | |
| `src/prereg.py`, `experiments/hypotheses.py`, `experiments/h4_robustness.py`, `experiments/human_study.py`, `experiments/measure_reliability.py`, `configs/measure_reliability.yaml`, holdout mode and per-image H3 in `experiments/attack_features.py`, their tests | 2026-12-24 | AI-written analysis scripts | Sarthak |
| Edits of 28 Dec: corrected facts in report sections 1, 2, 3.2 to 3.4, 4, 5 and the abstract; corrected slides 2, 5, 6, 9 and 10 and `docs/PRESENTATION.md`; this file, `CLAUDE.md` rule 1 and `docs/NOTEBOOK_ANSWER_NOTES.md` | 2026-12-28 | AI checked the text against the results files and corrected wrong or missing facts, at Ajay's request | |
| "Authors and AI use" (last text cell of the notebook, cell 46) | 2026-12-29 | AI-written at Ajay's request, as a short summary of this file | |
| Edits of 29 Dec: the report's opening note (it replaces the DRAFT note), the sentence on Das et al. (2026) in section 1, the Stevinson et al. reference; slides 1 (DRAFT label removed) and 3 (holdout numbers); checklist, guide and slide plan updated to match | 2026-12-29 | AI-written at Ajay's request and with Ajay's approval of the main wording | |
