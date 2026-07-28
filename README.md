# Leukemia Cell Classifier

Transfer-learning image classifier for Acute Lymphoblastic Leukemia (ALL)
blood-cell microscopy, with a drift-diffusion decision model on top of the
network logits as a step toward jointly modeling classification accuracy and
decision time.

## Task

Four-class classification of segmented peripheral blood smear images:
**Benign, Early, Pre, Pro**.

## Approach

A ResNet50 pretrained on ImageNet is adapted two ways, so the two standard
transfer-learning regimes can be compared side by side:

* **Fine-tuning:** all layers trainable, new 4-class head.
* **Feature extraction:** backbone frozen, only the final layer trained.

Training uses SGD with momentum, a step learning-rate schedule, and standard
augmentation (random resized crop and horizontal flip) on the training split
only. The best model by validation accuracy is kept.

## Drift-diffusion decision model

The second stage reframes classification as a decision process, following the
joint CNN-plus-evidence-accumulation approach of Holmes et al. (2019). The
network softmax outputs are converted to one-vs-rest log-odds, which serve as
per-class drift rates in a racing-accumulator drift-diffusion model (DDM). Each
class accumulates noisy evidence toward a single boundary and the first to cross
wins, producing both a decision and a simulated reaction time.

Two honest caveats. First, the drift rates come from the network's own logits,
not from expert-graded image difficulty, so this simulates a decision process
from model confidence rather than comparing against real human behavioral data.
Second, in the original course submission this integration was left as a
non-functional attempt and listed as future work. This repository implements a
working version of it: the racing-accumulator formulation replaces an earlier
rule that could resolve to the wrong class. On confident inputs the DDM now
agrees with the network the large majority of the time, with reaction times that
lengthen as the inputs get more ambiguous, which is the accuracy-versus-time
signal the approach is meant to expose.

## Data

Acute Lymphoblastic Leukemia (ALL) image dataset, Aria et al. (2021), on Kaggle:
3256 peripheral blood smear images from 89 suspected ALL patients, with stage
confirmed by flow cytometry. Expected as `archive.zip` in the working directory,
extracting to `ALL/Segmented/<class>/`. The dataset is not committed to this
repo. Confirm the dataset's license and attribution terms on its Kaggle page
before publishing.

## Results

From a representative 10-epoch run (see the paper for details):

* Fine-tuned ResNet50: 99.23 percent best validation accuracy
* Feature-extractor ResNet50: 95.25 percent best validation accuracy

Misclassifications concentrate between the morphologically similar stages
(Benign/Early and Early/Pre). Replace with your own console summary after a run.

## Usage

```
pip install -r requirements.txt
python leukemia_classifier.py
```

The script is organized into `# %%` cells, so it also runs cell by cell in
Spyder or VS Code.

## Files

* `leukemia_classifier.py` data loading, both training regimes, loss curves,
  and the drift-diffusion decision model
* `requirements.txt` dependencies

## Attribution

The training and visualization scaffolding, the `imshow` helper, the
`train_model` loop, the augmentation transforms, and the fine-tune versus
feature-extractor structure, is adapted from the PyTorch "Transfer Learning for
Computer Vision" tutorial by Sasank Chilamkurthy, released under the BSD
3-Clause license:
https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html

The CNN-plus-DDM approach follows Holmes et al. (2019); the diffusion decision
model itself follows Ratcliff and McKoon (2008). The four-class ALL adaptation
and the code here are the author's own.

Because part of this repo derives from BSD-licensed code, add a LICENSE file
carrying the upstream BSD 3-Clause notice before publishing. This is a
packaging note, not legal advice.

## References

* Holmes, W. R., O'Daniels, P., and Trueblood, J. S. (2019). A joint deep neural
  network and evidence accumulation modeling approach to human decision-making
  with naturalistic images. Computational Brain and Behavior, 2(4), 320-334.
* Ratcliff, R., and McKoon, G. (2008). The diffusion decision model: theory and
  data for two-choice decision tasks. Neural Computation, 20(4), 873-922.
* Trueblood, J. S., Holmes, W. R., Seegmiller, A. C., and Douds, J. (2018). The
  impact of speed and bias on the cognitive processes of experts and novices in
  medical image decision-making. Cognitive Research: Principles and
  Implications, 3, 28.
* Aria, M., et al. (2021). Acute Lymphoblastic Leukemia (ALL) image dataset.
  Kaggle.
* Chilamkurthy, S. Transfer Learning for Computer Vision Tutorial. PyTorch
  Tutorials.

## Notes

Reworked from a graduate ML course notebook into a single reproducible script:
fixed the train/val transform handling so augmentation applies to training only,
consolidated training into one function that tracks history and keeps the best
checkpoint, replaced the non-functional DDM decision rule with a working
racing-accumulator version, and removed the Colab-specific setup.
