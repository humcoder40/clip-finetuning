# Assignment 4: CLIP Fine Tuning and LoRA

**Name:** Humayun Naseem  
**Roll no:** BSCS-23002

## About

The goal was to take a pretrained CLIP model and make it better at matching images with the right captions. We compare two ways of fine tuning. Full fine tuning updates all weights. LoRA freezes the base model and only trains small low rank adapters. We also keep a plain pretrained CLIP as the baseline so we can see if fine tuning actually helped.

## Goal

We wanted higher retrieval scores on a held out test set. That means better image to text and text to image Recall at 1 and Recall at 5. We also wanted a method that does not need too much GPU memory or a huge checkpoint. Ideal result is better matching with less cost.

## Data

Training used the teacher Flickr8k archive. We kept one caption per image with seed 42 and used a 70 / 15 / 15 train val test split. The full train set had 5663 pairs.

For an extra check we made our own frozen Flickr30k eval set with 1200 pairs and no overlap with Flickr8k. Flickr8k was for training and the main held out test. Flickr30k was only for before / after comparison.

## What we did

We loaded `openai/clip-vit-base-patch32`. We wrote the symmetric contrastive loss ourselves instead of using the built in CLIP loss. Then we ran three main setups:

- **Baseline** — original CLIP with no training
- **Full fine tuning** — all weights trainable
- **LoRA** — only adapter weights trainable (rank 8)

We trained on the Flickr8k train split and picked the best method using validation and the held out Flickr8k test set. After that we also measured the same Flickr30k set before and after LoRA.

We also tried a stronger LoRA setup and a milder full fine tune. Those runs beat baseline but they did not beat the first full data LoRA. So the final pick stayed the simple LoRA run.

## Why these methods

Baseline is needed so we know the starting point. Full fine tuning is the normal way people update a whole model so it is a fair comparison. LoRA is useful because CLIP has many parameters and training all of them can overfit and make a very large checkpoint. LoRA keeps most weights frozen and only learns a small update. That uses less memory and saves a much smaller file while still adapting the model to our captions.

## Results

On the held out Flickr8k test set LoRA was the best:

| Method | I2T R@1 | T2I R@1 |
| --- | --- | --- |
| Baseline | 54.2% | 53.9% |
| Full FT | 53.6% | 54.8% |
| LoRA | 60.7% | 61.4% |

Full fine tuning got a very low training loss but that did not turn into the best retrieval. Fitting the train set harder was not the same as better matching.

On our Flickr30k eval set LoRA also helped. Image to text R@1 went from 58.7% to 61.5%. Text to image R@1 went from 56.9% to 62.9%. All six metrics we tracked improved after LoRA.

## Cost

| | Full FT | LoRA |
| --- | --- | --- |
| Trainable params | 151,277,313 (100%) | 491,520 (~0.32%) |
| Train time | ~363 s | ~256 s |
| Checkpoint size | ~581 MB | ~5.4 MB |

LoRA won on scores and on cost.

## Final choice

We chose full data LoRA as the final method. It gave the best recall on the held out Flickr8k test set. It also improved our Flickr30k eval set. It used few trainable parameters and made a small checkpoint. Full fine tuning overfit the train set more and did not win retrieval.

## Folder layout

```text
CLIP-Fine-Tuning-Assignment/
├── README.md
├── CLIP_Full_vs_LoRA.ipynb
├── reports/report.pdf
├── results/comparison.csv
├── results/plots/
├── checkpoints/
├── archive/          # teacher Flickr8k data (local)
└── eval_flickr30k/   # my frozen eval set (local)
```

## How to run

1. Open `CLIP_Full_vs_LoRA.ipynb` in this folder
2. Run all cells from top to bottom
3. A GPU is needed for normal speed

The notebook fills the comparison table and writes results and plots.

## Outputs

- `results/comparison.csv` — main metric table
- `results/plots/` — the five required plots
- `reports/report.pdf` — written report with answers to the notebook questions
- `checkpoints/clip_lora/` — winning LoRA adapter configs
- `checkpoints/full_finetuned/` — full fine tune configs

## Checkpoints

Weight files are too big for GitHub so they are on Drive.

[Google Drive checkpoints](https://drive.google.com/file/d/1SbrcOxtNz51BQFI490lIwP4qVzV3_i90/view?usp=sharing)
