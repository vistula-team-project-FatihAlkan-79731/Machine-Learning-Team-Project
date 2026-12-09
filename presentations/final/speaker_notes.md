# Final presentation — speaker notes

Group 11 · 5 minutes · about 35 seconds per slide.

1. **cover** — Introduce the team and the question in one sentence: we predict where and when injury collisions are likely in Greater London, so prevention can be targeted.
2. **task** — Explain framing: per cell and per window, probability of at least one collision. Stress leakage-safe design and the class imbalance.
3. **data** — All data is open. Everything is aligned to cell and window and lagged so nothing from the future leaks in.
4. **method** — Walk the pipeline left to right in about 40 seconds.
5. **results** — Top 5% of cell-windows contain 29% of all collision windows. Precision is low in absolute terms because single collisions are rare and partly random: this is a ranking tool. Be honest that LightGBM equals XGBoost.
6. **findings** — One sentence per card. Key message: the leakage and random-split results show why our strict design matters.
7. **app** — Switch to the live app here for 30 seconds if time allows: choose a Friday afternoon, click the top cell, show the explanation.
8. **close** — End on the headline number, then invite questions.
