# Does masked pretraining improve fNIRS workload decoding?

**Himisha Gupta**

## Research question

Can a compact transformer pretrained to reconstruct masked fNIRS signals improve classification of n-back task load for unseen participants and task-block positions, particularly when only 10 participants are available for supervised learning?

## Evaluation

The cohort contains 64 participants and 95,232 overlapping windows from the public Tufts fNIRS2MW release. I defined low task load as 0/1-back and high task load as 2/3-back. A diagnostic trained on relative window order alone reached 99.3% balanced accuracy, reflecting the predictability of labels from the fixed task schedule. I therefore excluded each evaluated block group from the full training pipeline and scored it on held-out participants. All transformer comparisons used the same stride-10 sampling, encoder architecture, supervised data within budget, and epoch count.

## Findings

The reserved test set yielded a +0.0320 mean AUROC change with 38 labeled participants and +0.0190 with 10. In the reduced condition, balanced accuracy moved from 53.56% to 54.13%. The validation AUROC changes were −0.0174 and −0.0084, respectively. The gains on the reserved test set are small, and the observed result was sensitive to which participants were evaluated.

## Limitations

The fixed task schedule can still align signal drift, task order, and workload. Holding out block positions reduces direct reliance on the schedule but cannot separate these effects entirely. The paired bootstrap accounts for within-participant dependence in evaluation and does not capture training-seed variation. The reduced budget uses a single participant subset. Keeping supervised epochs constant also gives the budgets different numbers of gradient updates. The experiment concerns a public fNIRS task-load benchmark, with clinical and TD-fNIRS transfer outside its scope.

A follow-up experiment would repeat both budgets across participant subsets and seeds, match supervised update counts, and evaluate on a cohort with independently randomized task order.
