# NER for German Automotive Listing Titles
### eBay 2026 University ML Competition — Team NeuroNinjas1

Fine-tuned XLM-RoBERTa-base for Named Entity Recognition on German eBay automotive product titles.
**F-beta Score: 0.89** (β=0.2, precision-optimized) on 25,000 test titles.

> For full methodology, see `Documentation.pdf`.

---

## Problem

Given a raw German product title like:
```
Bosch Bremsscheibe vorne links 280 mm fuer BMW 3er E46
```
extract structured aspect–value pairs (manufacturer, part type, position, vehicle compatibility, etc.) across two automotive categories — brake component kits (Cat 1, 20 aspects) and engine timing kits (Cat 2, 18 aspects).

Evaluated on **F-beta with β=0.2** — precision is weighted far more heavily than recall. A false positive hurts ~25× more than a missed prediction, which shaped every decision in the pipeline.

---

## Solution

Fine-tuned `xlm-roberta-base` for token classification with layered confidence-based post-processing.

**Why XLM-RoBERTa:** Pre-trained on 100 languages including German. Its 250K BPE vocabulary handles German compound words, English brand names, and alphanumeric OEM codes in a single shared embedding space — no UNK tokens.

**Model:** Linear token classification head over 768-dim encoder outputs → 48 BIO label classes (B-/I- for 23 aspects + O).

**Training:** lr=2e-5, up to 15 epochs, early stopping (patience=3), 95/5 train-val split, FP16, T4 GPU (14.5 GB VRAM).

**BIO conversion:** Empty tag in raw data = continuation token (I-), not missing value. Correct handling of this was critical for multi-token entity spans.

**Inference:** Per-title forward pass → softmax confidence scores → layered filtering:
- Category-level base threshold: 0.80 (Cat 1), 0.78 (Cat 2)
- Single-token spans: 0.94 | Two-token spans: 0.88
- Purely numeric values: 0.96 | Values ≤ 2 chars: 0.97
- Category-specific aspect validation as a final filter

---

## Repo Structure

```
.
├── ebay_notebook.ipynb     # End-to-end Colab notebook
├── Documentation.pdf       # Detailed write-up
├── requirements.txt
└── README.md
```

---

## Quickstart

1. Place data files in Google Drive:
   ```
   MyDrive/eBay_ML_Challenge/Listing_Titles.tsv.gz
   MyDrive/eBay_ML_Challenge/Tagged_Titles_Train.tsv.gz
   ```
2. Open `ebay_notebook.ipynb` in Colab (T4 GPU), update `DRIVE_BASE`, run all cells.
3. Output: `submission_final.tsv.gz` (~45 min on T4)

```bash
pip install -r requirements.txt
```
