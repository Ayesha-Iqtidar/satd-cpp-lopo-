# Self-admitted technical debt detection in C++ comments: a leave-one-project-out study

Code for the paper **"Cross-Project Detection of Self-Admitted Technical Debt in C++ Comments: DistilBERT, Lightweight Baselines and Tag-Rule Hybrids on CppSATD"**.



## What this is

Self-admitted technical debt (SATD) is technical debt that developers admit in code comments, such as "TODO: fix this hack". This repository holds the code that compares simple detectors with a fine-tuned DistilBERT on the CppSATD corpus, testing each model on a project it never saw during training (leave-one-project-out, LOPO).

Main findings (macro F1 over the 5 held-out projects, mean of 3 seeds):

|Model|Plain F1|With tag rule (hybrid) F1|
|-|-|-|
|Tag rule only (TODO, FIXME, HACK, XXX)|0.8572||
|TF-IDF + logistic regression (M2)|0.8613|0.8983|
|TF-IDF + linear SVM (M3)|0.8628|0.8966|
|TF-IDF + logistic regression, matched negatives (M2s)|0.8409|0.8823|
|DistilBERT, 64 tokens (D64\_r4)|0.8755|0.9041|

DistilBERT is not shown to beat the strongest classical baseline: the paired bootstrap interval for DistilBERT minus the SVM includes zero (plain +0.0127, 95% CI -0.0182 to 0.0511; hybrid +0.0076, 95% CI -0.0013 to 0.0164). Adding the tag rule to any learned model helps more than the choice of model. See the paper for the full tables, calibration results and duplicate analysis.

## Data

CppSATD v3, Zenodo [10.5281/zenodo.15562944](https://doi.org/10.5281/zenodo.15562944), licence CC BY 4.0. 531,367 C++ comments from 5 projects (Bitcoin, Godot, React Native, Swift, TensorFlow), 13,069 labelled SATD (2.46%).
**The data is not copied into this repository.** Download `cppsatd.csv` from the Zenodo record and cite the dataset authors if you use it. Expected columns: `comment\\\_id, commenttext, preceding\\\_code, succeeding\\\_code, file\\\_id, projectname, annotation`.

## Repository contents

|File|Purpose|
|-|-|
|`SATD\\\_CppSATD\\\_Merged\\\_Notebook.ipynb`|The whole pipeline in paper order (Sections 0 to 6)|
|`satd\\\_core.py`|Data loading, LOPO splits, models, metrics, hybrid rule|
|`make\\\_figures.py`|Draws Figures 1 to 3 (numbers are typed in from the paper's tables)|
|`fig1\\\_prevalence.png`, `fig2\\\_plain\\\_vs\\\_hybrid.png`, `fig3\\\_gain\\\_forest.png`|The three figures of the paper|
|`references.bib`|References in BibTeX|
|`CITATION.cff`|How to cite this repository|

## How to run

The notebook was written for Kaggle.

1. Upload `cppsatd.csv` and `satd\\\_core.py` as Kaggle datasets, and set the paths at the top of Section 0.
2. Open the notebook. `RUN\\\_TRAINING = False` by default, so it only reads saved predictions on CPU. Download the predictions from \[ZENODO PREDICTIONS DOI] and add them as a Kaggle dataset.
3. Run Sections 0 to 6 in order. Section 5 writes CSV result files to `/kaggle/working/cpu\\\_results/`.
4. Retraining (Section 3) needs a GPU. We used one Tesla T4. One DistilBERT run took about 273 s on average. Set `RUN\\\_TRAINING = True` to retrain.

Requirements: Python 3, numpy, pandas, scikit-learn, scipy, torch, transformers, matplotlib.

## Experimental settings

* Protocol: leave-one-project-out, 5 folds, macro F1 over projects.
* Seeds: 11, 22, 33.
* TF-IDF: 1 to 2 grams, min\_df 2, up to 200,000 features, sublinear TF. Logistic regression is class-balanced; C chosen on validation average precision.
* DistilBERT: `distilbert-base-uncased`, 64 tokens, 4 negatives per positive in training.
* Hybrid rule: a comment with a tag is SATD; otherwise the score must reach a threshold tuned on validation data.
* Statistics: paired, seed-averaged cluster bootstrap over distinct normalised comments within each project, 10,000 repetitions, seed 2026.

## Limitations

* Only five open-source C++ projects, so conclusions about other languages or projects are not supported.
* Dataset labels are the original CppSATD annotations and were not re-annotated by us.
* Some analyses in the paper (the 128-token and 16:1 DistilBERT runs) are incomplete. This is stated in the paper.
* \[STATE HERE WHETHER THE HYBRID ANALYSIS WAS PRE-REGISTERED OR POST HOC.]

## Use of AI tools

For code generation

## Licence

Code: Apache-2.0. The CppSATD data keeps its own CC BY 4.0 licence.

