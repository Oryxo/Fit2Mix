# Third-party materials

The MIT license covers the Fit2Mix project code and bundled student weights.
It does not relicense external data, models or dependencies.

| Material | Source / scope |
| --- | --- |
| GIFT-Eval protocol and Seasonal Naive reference scores | [SalesforceAIResearch/gift-eval](https://github.com/SalesforceAIResearch/gift-eval). The reference CSV is retained for benchmark normalization. Its upstream license is included as `reference/GIFT_EVAL_LICENSE`. |
| GIFT evaluation datasets | [Salesforce/GiftEval](https://huggingface.co/datasets/Salesforce/GiftEval). Not redistributed. Consult upstream dataset-specific terms. |
| ETT datasets | [zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset). Not redistributed. |
| Other LTSF dataset download references | [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library). Not redistributed. |
| Training teacher | [autogluon/chronos-2-small](https://huggingface.co/autogluon/chronos-2-small), fixed revision recorded in the model provenance. Code, weights and generated teacher prediction archives are not redistributed. |
| Python dependencies | NumPy; optional PyTorch, pandas, scikit-learn, GluonTS, datasets, python-dotenv and toolz. Installed separately under their own licenses. |

The eleven source datasets named in `docs/TRAINING.md` and their raw training windows are not included. Users preparing new training inputs must obtain them under the applicable source terms.
