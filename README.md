# molprop — molecular property prediction and compound prioritisation

A reproducible Python pipeline that goes from raw ChEMBL bioactivity records to
a ranked shortlist of compounds, with every number traceable back to the data
and code that produced it.

```
fetch  →  standardise  →  featurise  →  split  →  train  →  prioritise
ChEMBL     RDKit           RDKit        scaffold  sklearn   gates + ranking
```

Built around hepatitis C virus bioactivity data (ChEMBL target `CHEMBL379`),
continuing earlier QSAR work on the HCV NS5B RNA-dependent RNA polymerase. The
target is a config value, so the same pipeline runs against any ChEMBL target.

---

## Results

Run on 4,000 ChEMBL EC50/IC50 records for CHEMBL379, curated to **2,647 unique
structures** across **1,114 Bemis–Murcko scaffolds**, split by scaffold into
2,118 training and 529 held-out compounds.

![Activity distribution](results/figures/activity_distribution.png)

The label spans six orders of magnitude in potency, centred near 1 µM, with a
thin tail of nanomolar compounds — so the model has little data where it
matters most.

| Model | CV RMSE | CV MAE | CV R² | CV Spearman |
|---|---|---|---|---|
| **Random forest** | **0.689** | **0.522** | **0.616** | **0.788** |
| Gradient boosting | 0.715 | 0.546 | 0.586 | 0.766 |
| Ridge | 1.568 | 1.093 | −0.990 | 0.536 |
| Mean baseline | 1.113 | 0.930 | −0.002 | −0.068 |

![Cross-validated RMSE by model](results/figures/model_comparison.png)

Random forest on the held-out set, scored once: **RMSE 0.710, MAE 0.577,
R² 0.602, Spearman 0.795** on the pActivity scale.

Read that as: typical error around 0.6–0.7 log units, roughly a factor of 5 in
potency. Too coarse to rank two close analogues, useful for separating
micromolar from nanomolar chemistry — which is what a prioritisation step needs.
The baseline row is there on purpose: a model is only interesting if it beats
predicting the mean, and this one roughly halves the error.

Of the 529 held-out compounds, 262 pass all drug-likeness gates and 11 fall
outside the applicability domain.

![Held-out predictions](results/figures/predicted_vs_observed.png)

The flattening at both extremes is regression to the mean — the model pulls
predictions toward the centre of the training distribution. Worth knowing
before trusting a prediction at the top of the range.

---

## Why the pipeline is built this way

**Scaffold splitting, not random.** A random split puts close analogues of a
test compound in the training set, and the reported error flatters the model.
Splitting on Bemis–Murcko scaffolds means no scaffold appears on both sides, so
the score reflects performance on genuinely new chemistry. Cross-validation
uses `GroupKFold` on the same scaffolds, so the CV and hold-out numbers are
comparable. Both strategies are implemented, so the gap can be measured.

**Standardisation before deduplication.** The same compound arrives as a free
acid, a sodium salt and a zwitterion. Without fragment selection and charge
neutralisation these become three rows, and a duplicate can land on both sides
of the split. Structures collapse on InChIKey after cleanup.

**Replicate disagreement is a filter, not an average.** When two measurements of
one structure differ by more than a log unit, at least one is wrong. Averaging
them produces a confident-looking wrong label, so those structures are dropped
and counted.

**Attrition is reported, never silent.** Curation records how many rows were
unparseable, out of element scope, size-filtered, curator-flagged, unlabelled or
inconsistent. On this run, 4,000 raw rows became 2,647 structures — that
reduction is visible in the manifest rather than buried.

**Gates flag, they don't delete.** A compound failing Lipinski, QED or PAINS
stays in the output with the reason recorded, so a chemist can overrule it.

**Applicability domain.** Each ranked compound carries its Tanimoto similarity
to the nearest training compound. A prediction for something unlike anything
seen in training is extrapolation, and the output says so.

---

## Install and run

Requires Python 3.10+.

```bash
git clone <your-repo-url> && cd molprop
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make test          # 100 tests
make all           # full pipeline: fetch → prioritise
```

Individual stages, so slow steps run once:

```bash
molprop fetch        # download raw bioactivity data
molprop prepare      # standardise structures and featurise
molprop train        # compare models, score the hold-out set
molprop prioritise   # rank compounds
molprop all --skip-fetch   # reuse raw data already on disk
```

A full run takes roughly three minutes: about 30 s fetching, 20 s featurising,
100 s training.

---

## Configuration

Every parameter that changes a result lives in `config/default.yaml`, so a run
is described by that file plus the git commit recorded in the manifest. Point
at a different target, or switch to a classification task, without touching the
code:

```yaml
data:
  target_chembl_id: CHEMBL379     # any ChEMBL target
  activity_types: [EC50, IC50]

split:
  strategy: scaffold              # scaffold | random

model:
  task: regression                # regression | classification
  candidates: [ridge, random_forest, gradient_boosting]

prioritise:
  max_lipinski_violations: 1
  min_qed: 0.4
  require_no_pains: true
```

```bash
molprop --config config/my_target.yaml all
```

---

## Reproducibility and traceability

Each stage appends to `results/run_manifest.json`:

- git commit (with `-dirty` when the tree has uncommitted changes)
- versions of RDKit, pandas, NumPy, scikit-learn, SciPy
- the full config as used
- SHA-256 of every file read and written
- the metrics that stage produced

So a number in a report points back to a stage, a config and an input checksum.
If a figure changes between runs, the changed checksum shows which input moved.
Seeds are set for splitting and every estimator, and `make lock` freezes exact
dependency versions.

---

## Repository layout

```
config/default.yaml          all tunable parameters
src/molprop/
  config.py                  YAML config with dotted-key lookup
  fetch.py                   ChEMBL REST client, paginated with retries
  standardize.py             RDKit cleanup, label curation, dedup, attrition report
  descriptors.py             21 descriptors + Morgan fingerprint + scaffolds + rules
  splits.py                  scaffold and random splits, grouped CV
  models.py                  model zoo, metrics, selection, persistence
  prioritize.py              gates, Tanimoto applicability domain, ranking
  plots.py                   publication-ready figures (300 dpi)
  pipeline.py                stage orchestration
  cli.py                     command-line interface
  provenance.py              run manifest: git, versions, checksums
tests/                       100 pytest tests
results/                     metrics, predictions, shortlist, figures, manifest
```

## Outputs

| File | Contents |
|---|---|
| `results/model_comparison.csv` | cross-validated metrics per candidate |
| `results/predictions.csv` | observed vs predicted, with split assignment |
| `results/prioritised_compounds.csv` | ranked shortlist with gates and domain flags |
| `results/feature_importances.csv` | top features by importance |
| `results/run_manifest.json` | provenance for every stage |
| `results/figures/` | five figures at 300 dpi |

The figures and metric files above are committed, so the results are visible
without running anything. `results/predictions.csv` and the serialised model
are regenerable and stay untracked.

## Testing

100 tests covering standardisation (salts collapse to one parent, InChIKeys are
stable across input forms, metals rejected, replicate policies), featurisation
(descriptor values checked against known molecules, fingerprint invariance,
analogues share a scaffold), splitting (no scaffold crosses the train/test
boundary — the property the whole design rests on), models (metrics verified by
hand, a model with signal beats the baseline, round-trips through disk) and
prioritisation (gate reasons, ranking order, similarity bounds).

```bash
make test
pytest tests/test_splits.py -v
```

## Limitations

- Activity data is aggregated across assays; different protocols are not
  directly comparable, so some label noise is structural.
- The applicability domain uses a single nearest-neighbour Tanimoto cut, which
  is a rough test.
- Hyperparameters are sensible defaults, not tuned; a nested CV search would
  likely improve on them.
- Regression to the mean at both extremes means top-ranked predictions are
  conservative.

## Data and licence

Bioactivity data from [ChEMBL](https://www.ebi.ac.uk/chembl/) (EMBL-EBI),
released under CC BY-SA 3.0. Code under the MIT licence.
