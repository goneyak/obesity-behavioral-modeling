# Dataset definitions and classification terminology

The [2025 submitted report](../doc/project_report.pdf) is preserved as an academic record. The pre-audit GitHub implementation and V1.1 are later revisions. Use the definitions here for the current implementation.

## Variable definitions

The [UCI dataset documentation](https://doi.org/10.24432/C5H31Z) and [data paper](https://doi.org/10.1016/j.dib.2019.104344) define the source attributes. In particular, SCC means **calorie consumption monitoring**, not sweetened-beverage consumption. The historical report Appendix A contains the latter incorrect description. The current V2 topic mapping already uses calorie monitoring.

| Field | Interpretation |
| --- | --- |
| Age | Age in years |
| Gender | Recorded gender category |
| Height | Height in metres |
| Weight | Weight in kilograms |
| CALC | Alcohol consumption frequency category |
| FAVC | Frequent high-calorie food consumption |
| FCVC | Vegetable consumption frequency score |
| NCP | Main-meal count/encoded value |
| SCC | Calorie consumption monitoring (yes/no) |
| SMOKE | Smoking status |
| CH2O | Daily water consumption encoded score |
| family_history_with_overweight | Family history of overweight |
| FAF | Physical activity frequency score |
| TUE | Technology use encoded score |
| CAEC | Between-meal food consumption frequency |
| MTRANS | Transportation mode (nominal category) |
| NObeyesdad | Recorded seven-category obesity label |

Fractional questionnaire values are retained; encoded scores are not automatically physical quantities. The data include synthetic observations.

## Classification, not prospective risk prediction

The current classifier estimates membership in the recorded binary label (Obesity Types I–III versus other categories) using 14 predictors. It excludes height, weight and derived BMI. Its class-weighted logistic score is not a calibrated probability of future obesity. The [current classifier notebook](../code/3_prediction.ipynb) and [inference contract](o05-prediction.md) already use recorded-label classification terminology. Historical references to risk prediction describe earlier versions, not the supported inference contract.

BMI exclusion in the classification task is a research design choice to avoid reconstructing a BMI-related target. The descriptive clustering task is distinct: V1.1 groups lifestyle features, while the 2025 report used clinical and lifestyle features including BMI. Neither historical record is rewritten.

MTRANS is nominal; the current baseline retains its historical integer encoding, which imposes an artificial numeric ordering. One-hot encoding and alternative mixed-data distances are possible methodological alternatives, not changes to the present research. The V1.1 archive, its blob inventory, original PDF, source data and active model remain unchanged.
