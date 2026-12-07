# Explainable Steel Surface Defect Classification with ResNet18 and Grad-CAM

**EEB532 Pattern Recognition · Final Project · Topic 2**  
**Student:** Ierenne Novendah · **Student ID:** 1148906  
**Tools:** Python · PyTorch · Torchvision · Google Colab

[Overview](#01-overview) · [Research questions](#02-research-questions) · [Dataset](#03-dataset) · [Methodology](#04-methodology) · [Results & figures](#05-results--figures) · [Discussion](#06-discussion) · [What I learned](#07-what-i-learned) · [Conclusion](#08-conclusion) · [Reproduce](#09-reproduce) · [References](#10-references)

## Final Project Report

**Interactive report:** [https://ierenne.github.io/industrial-surface-defect-classification/](https://ierenne.github.io/industrial-surface-defect-classification/)

**Report files and project materials:**
- [Final report (PDF)](Final%20Project%20Report/Final_Project_Report.pdf)
- [Presentation files](presentation/)
- [Colab notebook](Steel_Defect_GradCAM_Project.ipynb)
- [Source code](Code/steel_defect_gradcam_project.py)
- [Experimental results (figures)](Image/)
- [Experimental summaries (CSV)](Experiment%20Results/)

## 01 Overview

Steel surface inspection requires distinguishing defects with similar textures. This project uses an ImageNet-pretrained ResNet18 to classify six NEU-DET steel surface defect categories and applies Grad-CAM to examine image regions contributing to each prediction. The work builds on the [original industrial surface defect classification repository](https://github.com/amirhossein-sadeghi2003/industrial-surface-defect-classification), while extending the visual explanations and adding controlled training-parameter comparisons.

The original ResNet18 model achieved **91.39% validation accuracy**, versus **88.61%** for the baseline CNN. In the additional learning-rate experiment, `0.001` gave the highest observed validation accuracy (**94.44%**) among the three tested rates. These are **validation**, not independent test, results.

## 02 Research questions

1. How well does ResNet18 classify six steel surface defect categories compared with the baseline CNN?
2. How do Grad-CAM explanations differ when the target layer changes from ResNet18 Layer3 to Layer4?
3. How do learning rate, number of epochs, and batch size affect ResNet18 validation performance?

## 03 Dataset

The [NEU Surface Defect Database (NEU-DET)](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) contains **1,800 grayscale images** covering six classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, and `scratches`.

| Split | Images | Images per class |
|---|---:|---:|
| Training (80%) | 1,440 | 240 |
| Validation (20%) | 360 | 60 |
| Total | 1,800 | 300 |

No independent test set was included in the recorded experiments. The task is image classification; defect boundary annotations were not used.

![Representative NEU-DET samples](Image/sample_defect_images.png)

*Figure 1. Examples from the six defect categories.*

## 04 Methodology

The baseline CNN is trained from scratch on grayscale images. The ResNet18 model uses an ImageNet-pretrained backbone with its feature extractor frozen; the final fully connected layer is replaced by a six-class classification head.

| Setting | Original ResNet18 configuration |
|---|---|
| Input | 224 × 224 pixels, three channels |
| Preprocessing | Resize, ImageNet normalization; training augmentation |
| Optimizer / loss | Adam / CrossEntropyLoss |
| Learning rate | 0.0001 |
| Batch size | 16 |
| Training | 10 epochs |
| Grad-CAM target layers | `layer3[-1]` (14 × 14); `layer4[-1]` (7 × 7) |

For the Grad-CAM comparison, the input images, trained checkpoint, predicted classes, and confidence scores remain the same; only the target convolutional layer is changed. Additional learning-rate and batch-size trials start from fresh models, while the epoch comparison takes snapshots from one 20-epoch run.

## 05 Results & figures

### Model performance

| Model | Selected epoch | Validation accuracy | Macro F1 |
|---|---:|---:|---:|
| Baseline CNN | 14 | 88.61% | 0.8841 |
| ResNet18 | 10 | **91.39%** | **0.9081** |

![Baseline CNN training curves](Image/baseline_cnn_training_curves.png)

*Figure 2. Baseline CNN training and validation curves.*

![ResNet18 learning curves](Image/resnet18_training_curves.png)

*Figure 3. ResNet18 learning curves.*

![Model comparison](Image/model_comparison.png)

*Figure 4. Comparison of selected-checkpoint validation metrics.*

![ResNet18 confusion matrix](Image/resnet18_confusion_matrix.png)

*Figure 5. ResNet18 validation confusion matrix. Only 36 of 60 inclusion samples were correctly classified.*

### Prediction examples and Grad-CAM

[Open the full prediction examples](Image/prediction_examples_resnet18.png)

![ResNet18 prediction examples](Image/prediction_examples_resnet18.png)

*Figure 6. Twelve selected validation predictions, including two inclusion images misclassified as pitted surface. These examples are illustrative and not a separate test set.*

![Original Grad-CAM examples](Image/gradcam_resnet18_examples.png)

*Figure 7. Original Grad-CAM visualization with one image per class.*

[Open the full 12-image Grad-CAM visualization](Image/gradcam_resnet18_12_examples.png)

![Extended Grad-CAM visualization](Image/gradcam_resnet18_12_examples.png)

*Figure 8. Extended Grad-CAM visualization with two images per class (12 images).* 

[Open the full Layer3 versus Layer4 comparison](Image/gradcam_layer3_vs_layer4.png)

![Grad-CAM Layer3 versus Layer4](Image/gradcam_layer3_vs_layer4.png)

*Figure 9. Grad-CAM heatmaps and overlays for the same 12 images, comparing Layer3 and Layer4.*

### Experiment A: Learning rate

| Learning rate | Best epoch | Validation accuracy | Macro F1 |
|---|---:|---:|---:|
| 0.00001 | 10 | 50.00% | 0.4386 |
| 0.0001 | 10 | 91.39% | 0.9081 |
| **0.001** | **9** | **94.44%** | **0.9411** |

![Learning rate comparison](Image/learning_rate_comparison.png)

*Figure 10. Validation accuracy and loss at three learning rates.*  
[Learning rate results (CSV)](Experiment%20Results/learning_rate_summary.csv)

### Experiment B: Number of epochs

| Epoch | Validation accuracy | Validation loss |
|---|---:|---:|
| 5 | 90.28% | 0.8789 |
| 10 | 91.39% | 0.5885 |
| 20 | 91.67% | 0.3909 |

![Epoch comparison](Image/epoch_comparison.png)

*Figure 11. Training and validation curves over 20 epochs, highlighting epochs 5, 10 and 20.*  
[Epoch results (CSV)](Experiment%20Results/epoch_comparison_summary.csv)

### Experiment C: Batch size

| Batch size | Best validation accuracy |
|---|---:|
| 8 | **91.67%** |
| 16 | 91.39% |
| 32 | 91.39% |

![Batch size comparison](Image/batch_size_comparison.png)

*Figure 12. Validation accuracy across batch sizes 8, 16 and 32.*  
[Batch size results (CSV)](Experiment%20Results/batch_size_summary.csv)

## 06 Discussion

The original ResNet18 outperformed the baseline CNN overall, but the confusion matrix shows a weakness for the inclusion category: some inclusion samples were mistaken for pitted surface and scratches. The 12 selected prediction examples reinforce why accuracy should be considered alongside class-specific errors.

Layer3 typically produced more detailed, fragmented Grad-CAM activations; Layer4 showed smoother, broader regions. These maps indicate regions contributing to a class score, not ground-truth defect locations. Without localization labels, neither layer can be declared more accurate at detecting defect boundaries.

The learning-rate experiment produced the clearest performance difference, with `0.001` performing best among the tested settings. Increasing epochs beyond 10 yielded only a small gain in validation accuracy, and batch-size differences were modest. These findings are limited to the given data split and experimental settings.

## 07 What I learned

Working with the original PyTorch repository helped me understand transfer learning, training curves, confusion matrices, and how Grad-CAM relates feature-map activations to a classification decision. My individual extensions include producing **12 Grad-CAM examples**, comparing **Layer3 and Layer4**, and testing **learning rate, epochs, and batch size** in Google Colab. The original model training pipeline and baseline code are credited to the source repository.

## 08 Conclusion

ResNet18 achieved 91.39% validation accuracy on the six-class NEU-DET task, compared with 88.61% for the baseline CNN. Grad-CAM provided qualitative explanations that changed with the selected convolutional layer. Among the tested hyperparameters, learning rate had the strongest observed effect on validation performance.

The evaluation has important limitations: the validation set was used for model selection, no untouched test set was available, and the selected Grad-CAM examples were not quantitatively evaluated against defect-location annotations.

## 09 Reproduce

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database).
2. Install dependencies listed in [`requirements.txt`](requirements.txt).
3. Use the data layout documented in the [original repository](https://github.com/amirhossein-sadeghi2003/industrial-surface-defect-classification); training and validation contain six class folders under `data/raw/NEU-DET/`.
4. Run the original training scripts under [`src/`](src/) or follow the cells in [the project notebook](Steel_Defect_GradCAM_Project.ipynb).
5. Use the student extension for [Layer3 versus Layer4](src/compare_gradcam_layers.py) and the notebook's additional hyperparameter experiments.
6. Inspect the outputs in [`results/`](results/), [`Image/`](Image/) and [`Experiment Results/`](Experiment%20Results/).

The raw NEU-DET dataset and trained checkpoint may need to be downloaded or regenerated; they are not included automatically in this README.

## 10 References

1. He, K., Zhang, X., Ren, S., & Sun, J. (2016). [Deep Residual Learning for Image Recognition](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html). *CVPR*.
2. Selvaraju, R. R., et al. (2017). [Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization](https://openaccess.thecvf.com/content_ICCV_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html). *ICCV*.
3. Chattopadhyay, A., et al. (2018). [Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks](https://arxiv.org/abs/1710.11063). *WACV*. Discussed as related work, not implemented in this project.
4. Song, K., & Yan, Y. (2013). [A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects](https://doi.org/10.1016/j.apsusc.2013.09.002). *Applied Surface Science*, 285, 858–864.
5. [NEU-DET dataset (Kaggle)](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database).
6. [Original Industrial Surface Defect Classification repository](https://github.com/amirhossein-sadeghi2003/industrial-surface-defect-classification).

---

**Acknowledgment:** The baseline CNN, ResNet18 training workflow, and initial Grad-CAM implementation are based on the original public repository. The extended Grad-CAM and hyperparameter analyses are student project additions.
