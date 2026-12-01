# Reproduction and provenance

## Model identity

The authoritative identity is `fit2mix/weights/final_model.json`. All five final model assets listed there are copied byte for byte. Historical paths are provenance labels; the public API resolves the relocated packaged files directly. The independent initialization checkpoint is included for retraining.

`reference/source_manifest.json` maps original project files to release files and records their original SHA256 hashes. The frozen numerical modules are unchanged. The public API, CSV CLI, portable evaluator wiring, data preparation and source-training entrypoints are release adapters. `SHA256SUMS` covers all distributed files except itself. `verify_release.py` uses paths relative to its own directory and requires no installed package.

The weight loader checks JSON schemas, parameter shapes, finite values, payload hashes, expert hashes and the source hashes embedded in the original weight format. Hashes detect accidental corruption and version drift; they are not a signature establishing an untrusted publisher's identity.

## Benchmark protocols

LTSF normalization and split metadata are in `fit2mix/resources/ltsf_protocol.json`. The preparer checks both original CSV and normalized-array SHA256 hashes. The evaluator uses standardized float32 arrays with float64 error arithmetic. Its channel/origin grid excludes the last feasible origin, matching the project protocol. The aggregate is an unweighted arithmetic mean of the 28 task MSE/MAE values.

GIFT uses the official dataset adapter with the 97-task Seasonal Naive manifest hash `d89f8247cf455a953cdfb961b1ddd8fe452bfd8e3131b641fcc54234b710d949`. The pinned GluonTS version is 0.16.2. The evaluator preserves metric batch size 256, invalid-label masks, raw label dtype and full-visible-history seasonal denominators. The reported normalized score is `exp(mean(log(model_task_metric / seasonal_naive_task_metric)))`, not a mean of per-window ratios.

`fit2mix.evaluate --self-test` checks the streaming metric sums against GluonTS accumulators, chunk receipts, missing values, endpoint handling and resume bookkeeping. The evaluator shares no model state between worker processes and binds saved results to model, code and input hashes. Changing source files or moving input paths invalidates existing run identities; start a new output directory after such changes.

The archived GIFT result table is reproduced by `fit2mix.summarize` to the values in the main README. These exact values come from the final-selection artifacts. This release does not substitute rounded manuscript numbers or later rerun metrics into that table.

## Validation performed for this package

See `reference/release_verification.json` for the observed environment and completed checks. The release tests compare ten generated cases against forecasts saved from the original implementation, check weight corruption detection and confirm that inference imports no PyTorch. Fixtures contain generated signals only.

Inference outputs were bit-identical to the original implementation on the packaging machine. Portable regression tests allow a small tolerance for platform/BLAS differences. Checking these cases establishes packaging parity, not general forecasting accuracy. Full 97-task GIFT and 28-task LTSF runs are not part of the packaging test.

The complete 4,000-step readout stage was rerun using the original caches through the converter. It selected step 3,400, reproduced the minibatch index hash and validation score, and produced bit-identical tensors for all 2,430 parameters. Separately, twelve generated source windows passed the new JSONL-to-NPZ preparation path. Source data and generated training outputs are not redistributed as part of this release.

## Limits

The package predicts univariate points independently across channels; it does not implement probabilistic forecasts or cross-channel coupling. Shared parameter count excludes temporary local fits and workspaces. Historical development and configuration selection used benchmark feedback; upstream source/teacher overlap was not exhaustively deduplicated. Reproducing the released weights' predictions is supported directly. Reconstructing the entire historical pretraining pipeline from raw sources is outside the provided artifacts.
