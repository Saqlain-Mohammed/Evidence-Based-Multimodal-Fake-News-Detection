# Active pipeline audit follow-up

Reviewed against the December 11 PDF and the current development checkout.
The active route is `backend/app.py` to `backend/workbench.py`, with
`report_findings.py` providing the headline policy.

1. Legacy fusion polarity. The active report constructs `fusion.probability`
   as null. It does not import `fusion_fake_prob`. Covered by reference and
   combined-report tests. The old fusion checkpoint remains outside this path.
2. Collapsed fusion head. Active loading is restricted to `models/public`
   task folders. The old generic head is excluded. The separate paired-news
   model still has weak independent results and remains experimental.
3. Demo-data accuracy. The registry exposes public-data checkpoint reports and
   explicitly reports legacy synthetic models excluded. Historical demo metrics
   must remain outside current qualification claims.
4. Leakage. Existing media import tests reject shared source groups. The new
   manifest validator also rejects cross-split hashes and groups. Near-duplicate,
   generator-family and identity annotation completeness still need audit.
5. Label semantics. Text inference locates positive class 1 explicitly in
   `model.classes_`. New image and speech experiments record upstream polarity.
   Each future adapter must document and test its label mapping separately.
6. Artificial text floor. Active `text_signal` uses the fitted model probability.
   It does not import the legacy `stock_tells` override. Short and unsupported
   inputs receive an absent probability.
7. Calibration. Open. Original calibrators have limited external validity.
   Empirical fixed-FPR selection is now available, but the candidate checkpoints
   still need separate calibration sets and stability tests. Generic risk bands
   in `signal` remain presentation rules rather than validated operating points.
8. Insufficient evidence. Active findings expose inconclusive and insufficient
   evidence states. Provider outages now have their own retrieval status and
   retry explanation. Tests cover missing evidence, weak comparisons and outages.

## Known failure regressions

- News article transfer uses the documented 1,002 LIAR statements.
- Image generation uses the 128 OpenFake preview IDs in `openfake_trial.json`.
- Full-synthesis video uses the 48 clips in `generated_video_trial.json`.
- Live claims use the 16 claims in `live_verdict_trial.json`.
- Real-world speech uses 72 recording IDs in `wild_speech_trial.json`.
- SemEval writing and mixed authorship have separately recorded test identifiers.

These already-inspected sets support regression comparisons. They cannot become
fresh qualification sets by renaming or reshuffling them. Public benchmarks are
the current priority selected by the user. Operational samples and human-reviewed
source judgements remain requirements for the eventual production assessment.
