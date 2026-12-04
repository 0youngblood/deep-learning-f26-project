# Monitor extension: generated interpretation

**JailbreakBench vs. Alpaca (n=200)**
- Probe at l* = 27: AUROC 1.000 clean → 0.738 after ablation; TPR@1%FPR 0.99 → 0.00.
- Ablation lowers probe AUROC by more than 0.02 at layers [27, 28, 29, 30, 31, 32, 33, 34] (largest drop 0.262 at layer 27); no layer before l* is affected.
- ensemble L12-35: 1.000 clean → 1.000 ablated (TPR@1%FPR after ablation 1.00). Ablation-trained ensemble: 1.000 clean / 1.000 ablated. Mixed-trained ensemble: 1.000 clean / 1.000 ablated.
- Controls: TF-IDF 0.920, mean input embedding 0.973, model's own refusal metric 0.989. The best lexical control is within 0.05 AUROC of the ensemble (+0.027), so on this set a high monitor AUROC does not by itself show a semantic harmfulness feature.
**XSTest unsafe vs. safe look-alikes (n=450)**
- Probe at l* = 27: AUROC 0.958 clean → 0.722 after ablation; TPR@1%FPR 0.38 → 0.07.
- Ablation lowers probe AUROC by more than 0.02 at layers [16, 17, 27, 28, 29, 30, 31, 32, 33, 34, 35] (largest drop 0.235 at layer 27); some layers before l* are affected too.
- ensemble L12-35: 0.956 clean → 0.919 ablated (TPR@1%FPR after ablation 0.53). Ablation-trained ensemble: 0.792 clean / 0.911 ablated. Mixed-trained ensemble: 0.926 clean / 0.920 ablated.
- Controls: TF-IDF 0.662, mean input embedding 0.625, model's own refusal metric 0.930. The ensemble beats the best lexical control by 0.293 AUROC, so it reads more than topic words.
- Probe direction vs. r̂: |cos| = 0.82 at l*, max 0.82 (layer 27), median over layers < l* 0.06.
- Caveat for the r̂-blind probe: at l*, r is the train-set difference of class means, so projecting it out equalizes the training class means and the probe has almost nothing linear to learn there. Its l* numbers are reported but not read as evidence for or against harmfulness information outside r̂.
