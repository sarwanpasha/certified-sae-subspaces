# certsae: decodable versus causal subspaces from SAE dictionaries

Code for selecting, certifying and causally testing the subspace of a network's activations that
carries a categorical target (for example, the model's own answer to a multiple-choice question).

The repository answers two questions that are usually conflated:

* **Which subspace is enough to decode the target?** The least-squares readout
  `B = Sigma^{-1} Sigma_hy` (*sufficiency*).
* **Which subspace must be removed to erase it, and which one does the model use?** The
  cross-covariance `Sigma_hy` (*necessity*).

Both have rank `c - 1` for a `c`-way target and both are available in closed form from
activations and labels. They are nearly orthogonal in practice and behave very differently under
intervention. `Cert-SAE` selects a small set of sparse-autoencoder (SAE) atoms whose span
approximates either target, with a certificate `eta_k` of the captured target energy. The
closed-form cross-covariance subspace can also be used to **warm-start** trained subspace search
(distributed alignment search, DAS).

Everything here runs from public models, public SAEs and public datasets.

---

## 1. Minimal working example (no GPU, no downloads, under 5 seconds)

```bash
pip install numpy
python examples/minimal_example.py
```

The example builds a toy network that reads a 64-dimensional activation through a linear map and
predicts one of 4 classes. From activations and predictions alone it computes the two subspaces
and checks the main statements. Expected output (seeded, deterministic):

```
rank of both subspaces: 3 (= c - 1)
principal cosines between readout and cross-covariance subspaces: [0.466 0.363 0.179]

1. linear decoding of the predicted class (held-out accuracy, chance = 0.32)
   full activation                       0.915
   projected onto the readout subspace   0.915   (sufficient)
   projected onto the covariance subspace 0.523
   after erasing the covariance subspace 0.323   (necessary: back to chance)
   after erasing the readout subspace    0.623
   residual cross-covariance after covariance erasure: 4.6e-16 of the original

2. fraction of the network's own predictions that change after erasure
   covariance subspace  flip rate 0.746   variance removed 0.498
   readout subspace     flip rate 0.724   variance removed 0.013
   random subspace      flip rate 0.192   variance removed 0.078

3. Stein identity: principal cosines between col(Sigma_hy) and
   col(Sigma G^T)  (predicted to coincide): [1.    1.    0.999]
   col(G^T)        (the raw gradient)     : [0.461 0.362 0.179]

4. Cert-SAE selection from a 256-atom dictionary (flip rate after erasing the selected span)
   k=5   Cert-SAE: eta_k=0.41 flip=0.261   |   mean-difference ranking: eta_k=0.33 flip=0.315
   k=10  Cert-SAE: eta_k=0.61 flip=0.509   |   mean-difference ranking: eta_k=0.43 flip=0.377
   k=20  Cert-SAE: eta_k=0.81 flip=0.617   |   mean-difference ranking: eta_k=0.64 flip=0.519
```

What to read from it:

1. A probe on the 3-dimensional readout subspace is as accurate as a probe on all 64 dimensions,
   and erasing the 3-dimensional cross-covariance subspace returns the probe to chance with zero
   residual cross-covariance.
2. On this toy network both closed-form subspaces change predictions far more often than a random
   subspace. In the language models studied with the scripts below, the readout is causally inert
   and only the cross-covariance subspace changes the answer; reproducing that contrast needs the
   LLM scripts.
3. The cross-covariance subspace equals the mean Jacobian of the logits transported by the
   activation covariance (Stein identity), and is not the raw gradient subspace.
4. Greedy selection captures more of the target per atom than ranking atoms by class-mean
   difference, and `eta_k` certifies how much.

The core of the method is a few lines; this is all you need to use it on your own activations:

```python
import numpy as np

def closed_form_subspaces(H, y, c, ridge=1e-2):
    """H: (n, d) activations, y: (n,) integer labels in [0, c). Returns orthonormal bases."""
    Hc = H - H.mean(0)
    Y = np.eye(c)[y]; Yc = Y - Y.mean(0)
    Sigma = Hc.T @ Hc / len(H)
    Sxy = Hc.T @ Yc / len(H)                                   # cross-covariance (necessity, causal)
    lam = ridge * np.trace(Sigma) / H.shape[1]
    B = np.linalg.solve(Sigma + lam * np.eye(H.shape[1]), Sxy) # readout (sufficiency, decoding)
    def orth(M):
        U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, s > s[0] * 1e-6]
    return orth(Sxy), orth(B)

def erase(H, Q, mu):                                           # orthogonal erasure of span(Q)
    return H - ((H - mu) @ Q) @ Q.T

def cert_sae(T, D, k):
    """T: (d, r) target with unit Frobenius norm, D: (d, m) unit-norm atoms.
    Returns k atom indices and the certificate eta_k (fraction of target energy captured)."""
    R, Qs, sel = T.copy(), np.zeros((D.shape[0], 0)), []
    for _ in range(k):
        Dr = D - Qs @ (Qs.T @ D); nr = (Dr ** 2).sum(0)
        score = ((R.T @ Dr) ** 2).sum(0) / np.maximum(nr, 1e-12); score[nr < 1e-8] = -1; score[sel] = -1
        i = int(score.argmax()); sel.append(i)
        q = Dr[:, i] / np.sqrt(nr[i]); Qs = np.c_[Qs, q]; R = R - np.outer(q, q @ R)
    return sel, 1.0 - float((R ** 2).sum())
```

---

## 2. Installation for the full experiments

```bash
git clone https://github.com/sarwanpasha/certified-sae-subspaces
cd certified-sae-subspaces
pip install -r requirements.txt
export CERTSAE_ROOT=./outputs        # data/ and results/ are written here
export HF_TOKEN=...                  # Gemma and Llama weights are gated on Hugging Face
```

Requirements: Python 3.9 or later, PyTorch 2.4 or later, one GPU. The language-model experiments
load a 7B to 9B model in bfloat16 and backpropagate through its upper layers, so plan for about
40 GB of GPU memory per process. The protein experiments need under 16 GB. All scripts are
resumable per fold: a fold whose result file exists is skipped, so delete an incomplete result
file before rerunning that fold.

Models, SAEs and data are downloaded automatically from Hugging Face:

| name used in `--cell` | model | SAE | layer |
|---|---|---|---|
| `gemma_L40` | `google/gemma-2-9b-it` | GemmaScope 16k (`google/gemma-scope-9b-pt-res`) | 40 |
| `goodfire_L19` | `meta-llama/Llama-3.1-8B-Instruct` | Goodfire (`Goodfire/Llama-3.1-8B-Instruct-SAE-l19`) | 19 |
| `llamascope_L25` | `meta-llama/Llama-3.1-8B-Instruct` | Llama Scope (`OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x`) | 25 |
| `qwen_L27` | `Qwen/Qwen2.5-7B-Instruct` | BatchTopK (`andyrdt/saes-qwen2.5-7b-instruct`) | 27 |
| protein | `facebook/esm2_t33_650M_UR50D` | InterPLM (`Elana/InterPLM-esm2-650m`) | 18, 24, 30 |

Tasks (`--task`): `mmlu` (4-way, letter answers), `mmlu2` (the same questions with numbered
options), `sst2` (2-way sentiment), `ioi` (2-way indirect object identification). Collateral
damage is measured on Alpaca instructions. The target is the model's own predicted answer.

---

## 3. Reproducing the experiments

All commands are run from `certsae/`. Each processes one fold (`--fold 0..4`); statistics are
paired across folds. Selection, training and every statistic use the training fold only; all
reported numbers are on the held-out fold.

### 3.1 Dictionary selection and baselines (sparse and dense)

```bash
python llm_selection_benchmark.py --mode sel --task mmlu --cell gemma_L40 --fold 0
python aggregate_selection_benchmark.py
```

Compares Cert-SAE (Euclidean and Sigma metric, with support-restricted erasure) against
mean-difference, ANOVA, OLS, attribution patching, k-sparse probes, group lasso, trained sparse
DAS and random atoms, and evaluates the dense subspaces: cross-covariance, readout, both, LEACE,
the ridge path between them, and DAS at ranks 3, 4 and 16.

### 3.2 Warm-started subspace search and controls

```bash
python warm_start_search.py --mode sel --task mmlu --cell gemma_L40 --fold 0 --root ./outputs_ws
```

DAS initialized at the closed-form cross-covariance subspace (200 steps), random-start DAS with
the same optimizer (200 and 800 steps), and margin-trained controls.

### 3.3 Other tasks, prompt formats and layers

```bash
python task_generalization.py --mode sel --task sst2  --cell qwen_L27  --fold 0 --root ./outputs_gen
python task_generalization.py --mode sel --task mmlu2 --cell gemma_L40 --fold 0 --root ./outputs_gen
python task_generalization.py --mode sel --task mmlu  --cell goodfire_L19 --layer 22 --fold 0 --root ./outputs_gen
python protein_extract.py                                  # once: ESM-2 activations, written to $CERTSAE_ROOT/data/esm650
python protein_das.py --layer 30 --fold 0
python aggregate_generalization.py ./outputs_gen $CERTSAE_ROOT
```

`--layer` overrides the layer of a cell; when no SAE exists at that layer the dense comparisons
still run. The Llama layers are reached through `--cell goodfire_L19 --layer <L>`.

### 3.4 Validated warm start (checkpoint selection on a held-out validation split)

```bash
python validated_warm_start.py --mode sel --task mmlu --cell gemma_L40 --fold 0 --root ./outputs_path
python protein_validated_warm_start.py --layer 30 --fold 0
python aggregate_validated_paths.py ./outputs_path $CERTSAE_ROOT
```

One fifth of the training fold is held out for validation. DAS is trained from the closed-form
subspace and from a random start with the same optimizer; checkpoints at 0, 100, 200, 400 and 800
steps are scored on validation and test. The aggregator applies one validation-only rule to both
starts (fewest steps whose validation interchange rate is within 0.02 of the best) and reports
paired test differences.

### 3.5 Jacobian measurement and Stein check

```bash
python jacobian_stein_check.py --mode sel --task mmlu --cell gemma_L40 --fold 0 --root ./outputs_jac
```

Backpropagates the answer logits to the last-token activation over 512 training prompts, stores
the principal cosines between the cross-covariance subspace and the covariance-transported mean
Jacobian (`diag.cos_S_SigG`) and the raw gradient subspace (`diag.cos_S_G`), and evaluates the
gradient subspace and a Jacobian-read oblique eraser as controls.

### 3.6 Probe-level analysis, layer study, synthetic and protein studies

```bash
python extract.py --model google/gemma-2-9b-it --tag gemma9b
python analyze.py --tag gemma9b --family gemma9b --layers 21 25
python causal2.py --model google/gemma-2-9b-it --tag gemma9b --family gemma9b --layer 25 --fold 0
python synth_theory.py --jobs 8
python check_theorems.py
python estimability_check.py
python protein_causal.py --layer 30 --fold 0
python null_target_controls.py --mode sel --task mmlu --cell llamascope_L25 --fold 0 --root ./outputs_null
```

---

## 4. What the experiments show

Numbers are means over 5 held-out folds; differences are paired per fold with standard errors.
`dmargin` is the drop in the clean answer's logit margin after erasing the subspace at the last
token, `KL` is the collateral change on unrelated Alpaca prompts (nats), and the interchange rate
is the fraction of answers that follow a swapped subspace.

**Decoding and causality separate.** Erasing the readout subspace leaves the model's answer
essentially unchanged in every language model tested, while erasing the cross-covariance
subspace of the same rank lowers the margin by 3.2 to 8.8 logits on MMLU. In ESM-2 (layer 30)
the cross-covariance subspace lowers the masked-residue margin by 0.59, the readout by 0.05 and a
random subspace by 0.01.

**Stein identity.** The cross-covariance subspace coincides with the mean logit Jacobian
transported by the activation covariance (principal cosines of at least 0.94 in every fold of
four models) and differs from the raw gradient subspace (cosines 0.32 to 0.70).

**Closed form versus trained search (MMLU, matched rank 3).** The closed-form subspace exceeds
DAS at every rank tested in Gemma-2-9B and Qwen2.5-7B and matches rank-3 DAS in the two
Llama-3.1-8B cells, with no training.

**Validated warm start versus fully trained DAS (same optimizer, 800 steps).** Difference in
`dmargin`, warm start minus random start:

| task | Goodfire | Llama Scope | Gemma | Qwen |
|---|---|---|---|---|
| MMLU | +0.226 ± 0.034 | +0.338 ± 0.062 | +2.841 ± 0.130 | +1.850 ± 0.291 |
| MMLU, numbered options | -0.412 ± 0.099 | +0.069 ± 0.037 | +0.865 ± 0.127 | +3.410 ± 0.265 |
| SST-2 | -0.146 ± 0.101 | +0.047 ± 0.032 | +0.093 ± 0.429 | +0.152 ± 0.367 |
| IOI | -0.218 ± 0.064 | -0.384 ± 0.020 | -0.999 ± 0.221 | -2.385 ± 0.129 |

ESM-2: +0.086 ± 0.007 at layer 24 and +0.482 ± 0.023 at layer 30. The warm start uses 0 to 400
steps where the random start uses 800.

**Where the method applies.** The closed-form subspace and the warm start help when the target
is carried by a direction shared across inputs: multi-class answers at later layers, sentiment
(where the warm start reaches the effect of fully trained DAS in 20 to 100 steps) and
masked-residue prediction. On IOI the direction that carries the answer depends on the names in
the prompt, a target-defined subspace is uninformative, and trained DAS is better in all four
models. Collateral KL of the warm start is lower than that of DAS in Qwen2.5-7B and higher in
several other settings. In ESM-2, random-start DAS trained with a higher learning rate reaches a
slightly larger effect than the warm start.

**Controls reported as nulls.** A Sigma-metric target, the ridge path between readout and
cross-covariance, a within-class discriminant, the second moment of the logit gradient, iterated
covariance erasure and a Jacobian-read oblique eraser do not improve on the plain
cross-covariance subspace. A subspace trained directly on the erasure margin reaches margin drops
of 13 to 27 logits but pushes accuracy below chance and loses the interchange property, so it is
an adversarial direction and not the answer variable.

---

## 5. Repository map

| file | purpose |
|---|---|
| `examples/minimal_example.py` | NumPy-only demonstration of the two subspaces, the Stein identity and Cert-SAE |
| `certsae/llm_selection_benchmark.py` | sparse selection rules, dense subspaces, DAS and LEACE under one protocol |
| `certsae/aggregate_selection_benchmark.py` | fold aggregation for the selection benchmark |
| `certsae/warm_start_search.py` | warm-started DAS, same-optimizer controls, margin-trained controls |
| `certsae/task_generalization.py` | closed form, DAS and warm start on other tasks, prompt formats and layers |
| `certsae/validated_warm_start.py` | training paths with a held-out validation split, ridge closed forms |
| `certsae/protein_das.py`, `certsae/protein_validated_warm_start.py` | the same comparisons on ESM-2 masked-residue prediction |
| `certsae/aggregate_generalization.py`, `certsae/aggregate_validated_paths.py` | paired statistics for the two studies above |
| `certsae/jacobian_stein_check.py` | mean logit Jacobian, Stein-identity check, gradient-subspace and oblique-eraser controls |
| `certsae/null_target_controls.py` | gradient second-moment and iterated-erasure controls |
| `certsae/llm_baselines.py`, `certsae/llm_revision.py`, `certsae/llm_revision2.py` | DAS, attribution patching, INLP, ridge path, erasure probes, sample-size scaling |
| `certsae/extract.py`, `certsae/analyze.py`, `certsae/causal2.py`, `certsae/saes.py` | activation extraction, probe-level sufficiency and necessity, layer study, SAE loaders |
| `certsae/protein_extract.py`, `certsae/protein_causal.py`, `certsae/protein_sites*.py`, `certsae/protein_revision.py` | ESM-2 extraction, selection and interventions, binding-site study |
| `certsae/synth_theory.py`, `certsae/synthetic_support.py`, `certsae/check_theorems.py`, `certsae/estimability_check.py` | synthetic planted-support study and numerical checks of the bounds |
| `certsae/summarize.py`, `certsae/agg_causal2.py` | fold aggregation for the probe-level and causal studies |

## 6. Output format

Each run writes one JSON file per fold under `<root>/results/`. For the language-model scripts
the file contains `dense` (and for the selection benchmark `sel`), a dictionary from method name
to `dmargin`, `kl`, `flip`, `acc`, `swap`, `steer`, `relvar` and, for trained subspaces,
`cos_cov` (principal cosines with the closed-form subspace). The validated scripts add
`v_dmargin`, `v_swap` and `v_kl` measured on the validation split.

## 7. License

MIT
