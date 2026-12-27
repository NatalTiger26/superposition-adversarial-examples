# Do the dev results depend on the computer? (27 Dec 2026, dev batch, exploratory)

`make reproduce-dev` was run from a clean clone on a second computer (Linux, WSL2, 1 CPU thread) and compared with the
committed results (Apple Silicon Mac). `decisions.csv` holds the H1 to H3 table of both runs for all 7 variants
(3 SAE seeds; 4 other diffusion noise seeds, which all use SAE seed 0).

| | Mac | Linux |
|---|---|---|
| Attacks: number of hits (FGSM, diffusion, both) | 157, 154, 140 | 157, 154, 140 |
| H1 decision, 7 variants | supported in all | supported in all |
| H2 decision, 7 variants | inconclusive in all | inconclusive 3, partly supported 2, contradicted 2 |
| H3 decision, 7 variants | supported in all | supported in all |
| H4 (dev), H5 (seeds 0 to 4) | contradicted, supported | contradicted, supported |
| Main run, H2 selectivity | -0.004 [-0.071, 0.063] | +0.063 [-0.002, 0.124] |
| Main run, H2 interference | +0.005 [-0.004, 0.014] | +0.014 [0.004, 0.023] |

**Why.** The SAE is the cause. Rounding differs slightly between computers, and thousands of training steps turn that into a
different SAE, even with the same seed: only 25% of the h2 decoder directions agree closely (cosine above 0.95). Copying the
Linux SAEs to the Mac and rerunning the analysis there gave the Linux table (to about 6 digits).

**What it means.**
- H1, H3, H4 and H5 decisions do not depend on the computer.
- H2 does. All 4 changed variants use SAE seed 0; with SAE seeds 1 and 2 H2 is inconclusive on both computers. The bootstrap
  interval covers the choice of images, not the choice of SAE, so it is too narrow for a claim about SAEs in general.
- The committed numbers and the holdout run use the Mac's SAEs, trained on 23 Dec. `make confirmatory` loads those files and
  does not retrain them. They must not be swapped after seeing results. SHA-256 of the two seed-0 files:
  - h1: `4c202ee0a25803ec6909379080a495d2fc39b8b4c7fede85caff3a5da3ce4f99`
  - h2: `a4429f8d007d07cf143e7ac70dcbc84480646c2579caf37496fcdaa34b985a1c`

Not rerun on Linux: the measure-reliability study (HPC) and the human study.
