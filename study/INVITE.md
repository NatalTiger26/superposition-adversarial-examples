# Message to send to annotators (draft, edit freely)

Drafted by Claude Code on 26 Dec 2026 for Sarthak (disclosed in `docs/AI_USE.md`). Attach `study/label.html`.
Do not say what the conditions are (adversarial, clean) or how many of each: that would bias the answers.

---

Hi! Could you help with our deep-learning course project? It takes about 10 minutes.

1. Open the attached file `label.html` in any browser (it works offline; nothing is uploaded).
2. Type a name or nickname and press Start.
3. You will see 120 tiny handwritten digits, one at a time. Click the digit you see (0 to 9), or "unclear" if you
   really cannot tell. Go with your first impression; there is no time limit, but there is no need to study them.
4. When you finish (or need to stop), press **Download my answers** and send me the file it saves (`<name>.csv`).
   If you close the page, your progress is kept in that browser, so you can continue later.

What is recorded: the name you type, your answer for each image and the time you spent on it. Nothing else.
The answers are used only for this course project and are not shared outside our team.

Thank you!

---

**For us, after the replies come in:** put each CSV in `study/labels/` and run `make study-analysis`. The answer key
`study/key.csv` must be the original one (its fingerprint is checked against the tracked `study/key.sha256`). Aim for
3 to 5 annotators; Fleiss' κ needs at least 2.
