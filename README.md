# RIP-MVD

Reasoning Invariance Preserving (RIP) for weakly supervised multimodal violence detection with missing modalities.

This repository is a clean PyTorch implementation of the method described in `INFFUS_RIP_Revise (6).pdf`. It keeps the MSBT six-way bottleneck fusion used by the surrounding project and adds:

- Reasoning Topology Preserving (RTP): attention-relation focal distillation with InfoNCE modality weighting;
- Hybrid Consistency Constraints (HCC): mask-gated IMCC and Gram-matrix FIPC;
- variance-based dynamic weights during training only.

## Installation

For a modern environment:

```bash
pip install -r requirements-modern.txt
```

The paper-era environment is listed in `requirements-legacy.txt`. The code avoids CUDA-only tensor construction and can run the smoke test on CPU.

## Data

Use the extracted XD-Violence RGB, Flow and VGGish features already used by the parent project. Set the six list paths and `gt` in `configs/xd_msbt.yaml`. RGB and Flow lists must contain five entries per Audio list entry; the loader validates this relation instead of silently misaligning modalities.

## Training

The default teacher checkpoint is the existing `../ckpt/MSBT_best_84.32.pkl`:

```bash
python -m rip.train --config configs/xd_msbt.yaml \
  --teacher-ckpt ../ckpt/MSBT_best_84.32.pkl
```

Training samples independent modality masks with `p=0.5`; a fully empty mask is replaced by a mask with one available modality. Checkpoints are written to `checkpoints/rip_best.pt` and component logs to `logs/train.json`.

## Missing-modality evaluation

```bash
python -m rip.evaluate --config configs/xd_msbt.yaml \
  --student-ckpt checkpoints/rip_best.pt \
  --missing-rates 0.99 0.75 0.50 0.25 \
  --output evaluation.json
```

Evaluation uses deterministic full, single-modality and bi-modality masks and the parent project's 16-frame snippet expansion for PR-curve AP. RTP/HCC and the teacher are not instantiated in inference.

This initial repository targets XD-Violence. CACE conversion, SOTA baselines, low-data tables, Shapley plots and exact paper AP reproduction are intentionally outside the automated smoke path.

