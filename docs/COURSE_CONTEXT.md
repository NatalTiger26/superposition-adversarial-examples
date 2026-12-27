# Course context

## Course

AI5109 Hands-on Deep Learning: CNN and CV Applications. Plaksha University, MSAI Term 3, 1 credit. Lead instructor Prof. Hamed Hassani (University of Pennsylvania). Teaching fellows Arushi Kalra and Gaurav Singh Rajput.

## Assignment

"Natural-looking adversarial examples using diffusion models", a Colab notebook given to the class on 20 Dec 2026. Working copy: `notebook/project_notebook.ipynb`. Original: `reference/` (local only).

The notebook has six tasks:

1. Partial noising and DDIM reconstruction (given code, written answer)
2. Targeted FGSM. implementation exercise: `targeted_fgsm`
3. Diffusion attack via guidance. implementation exercise: `attack_predictor`
4. Sweep over start time and guidance weight, choose settings on the dev batch
5. Diffusion purification defense. implementation exercise: `defense_predictor`
6. Frozen holdout evaluation, 24-image blind audit, discussion

## Rules that matter

- **The notebook says: "You are expected to do the code by yourself and have understood every line of it."** The course outline allows AI-written code with disclosure. On 24 Dec 2026 Ajay decided that the three notebook exercises are not graded separately (the project as a whole is assessed), so Claude Code wrote them, and `docs/AI_USE.md` says so. Both authors must be able to explain every line in the presentation.
- The course outline allows AI tools for code if their use is **disclosed**, and students remain responsible for correctness. All AI-assisted extension code is listed in `docs/AI_USE.md`.
- Settings are chosen on the dev batch only. The holdout is used once, after all choices are frozen.
- The SVM is an independent judge only. It is never used for gradients.

## Deadline and assessment

- Submission on Moodle or GitHub by **Tue 29 Dec 2026**.
- Followed by a 10-minute presentation with questions about the code.
- The course outline lists Project Labs at 20% of the course grade.

## Proposal

On 21 Dec 2026 we emailed Prof. Hassani and Gaurav proposing the superposition extension and asking whether a repository link can accompany the notebook. The proposal named the completed notebook, a code repository and a short report as the submission.

- Approval status: **approved.** Prof. Hassani replied on 25 Dec 2026: "Looks good to me". The reply did not mention the
  repository link separately.
