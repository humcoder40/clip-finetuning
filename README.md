Name: Humayun Naseem
Roll no: BSCS-23002
Assignment 4 CLIP Fine Tuning and LoRA

What this project is about
The goal was to take a pretrained CLIP model and make it better at matching images with the right captions. We compare two ways of fine tuning. Full fine tuning updates all weights. LoRA freezes the base model and only trains small low rank adapters. We also keep a plain pretrained CLIP as the baseline so we can see if fine tuning actually helped.

What we were trying to achieve
We wanted higher retrieval scores on a held out test set. That means better image to text and text to image Recall at 1 and Recall at 5. We also wanted a method that does not need too much GPU memory or a huge checkpoint. So the ideal result is better matching with less cost.

Data we used
Training used the teacher Flickr8k archive. We kept one caption per image with seed 42 and used a 70 15 15 train val test split. The full train set had 5663 pairs. For an extra check we made our own frozen Flickr30k eval set with 1200 pairs and no overlap with Flickr8k. Flickr8k was for training and the main held out test. Flickr30k was only for before after comparison.

What we did
We loaded openai clip vit base patch32. We wrote the symmetric contrastive loss ourselves instead of using the built in CLIP loss. Then we ran three main setups.

Baseline means the original CLIP with no training. Full fine tuning means all weights were trainable. LoRA means only adapter weights were trainable with rank 8. We trained on the Flickr8k train split and picked the best method using validation and the held out Flickr8k test set. After that we also measured the same Flickr30k set before and after LoRA.

We also tried a stronger LoRA setup and a milder full fine tune. Those runs beat baseline but they did not beat the first full data LoRA. So the final pick stayed the simple LoRA run.

Why we used these methods
Baseline is needed so we know the starting point. Full fine tuning is the normal way people update a whole model so it is a fair comparison. LoRA is useful because CLIP has many parameters and training all of them can overfit and make a very large checkpoint. LoRA keeps most weights frozen and only learns a small update. That should use less memory and save a much smaller file while still adapting the model to our captions.

What improved
On the held out Flickr8k test set LoRA was the best. Baseline image to text R at 1 was about 54.2 percent. Full fine tuning was about 53.6 percent. LoRA reached about 60.7 percent. Text to image R at 1 also went up with LoRA to about 61.4 percent. Full fine tuning got a very low training loss but that did not turn into the best retrieval. So fitting the train set harder was not the same as better matching.

On our Flickr30k eval set LoRA also helped. Image to text R at 1 went from about 58.7 percent to about 61.5 percent. Text to image R at 1 went from about 56.9 percent to about 62.9 percent. All six metrics we tracked improved after LoRA.

Cost side
Full fine tuning trained about 151 million parameters which is 100 percent of the model. LoRA trained about 491520 parameters which is about 0.32 percent. Full fine tuning took about 363 seconds in our run and LoRA took about 256 seconds. The full fine tune checkpoint was about 581 MB. The LoRA adapter was about 5.4 MB. So LoRA won on scores and on cost.

Final choice
We chose full data LoRA as the final method. It gave the best recall on the held out Flickr8k test set. It also improved our Flickr30k eval set. It used few trainable parameters and made a small checkpoint. Full fine tuning overfit the train set more and did not win retrieval.

Folder layout
README.md
CLIP_Full_vs_LoRA.ipynb
reports/report.pdf
results/comparison.csv
results/plots/
checkpoints/
archive/ teacher Flickr8k data
eval_flickr30k/ my frozen eval set

How to run
Open CLIP_Full_vs_LoRA.ipynb in this folder
Run all cells from top to bottom
A GPU is needed for normal speed
The notebook fills the comparison table and writes results and plots

Where to look for outputs
results/comparison.csv has the main metric table
results/plots has the five required plots
reports/report.pdf has the written report with answers to the notebook questions
checkpoints/clip_lora has the winning LoRA adapter
checkpoints/full_finetuned has the full fine tune weights

Checkpoints
If the full fine tune file is too big for GitHub put it on Google Drive.
Google Drive link: https://drive.google.com/file/d/1SbrcOxtNz51BQFI490lIwP4qVzV3_i90/view?usp=sharing
