# Facial Emotion Recognition with Transfer Learning

MSc Advanced Computer Science dissertation, University of Strathclyde (2026).

This project compares six ImageNet-pretrained CNNs for six-class facial emotion recognition (anger, disgust, fear, happiness, sadness, surprise) on the Oulu-CASIA NIR&VIS facial expression database. Every model uses the same pipeline, so the comparison is fair. **ResNet50 performed best, with 95.2% test accuracy on a random image split** (see [Evaluation caveat](#evaluation-caveat)).

**Tech:** Python · TensorFlow / Keras · scikit-learn · pandas · Matplotlib / Seaborn · Google Colab (GPU)

## Results

Test set: 6,492 images (10% of the data, stratified by emotion).

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| **ResNet50** | **95.19%** | **95.22%** | **95.19%** | **95.20%** |
| Xception | 81.48% | 81.51% | 81.48% | 81.49% |
| MobileNetV2 | 68.79% | 69.15% | 68.79% | 68.66% |
| EfficientNetB0 | 60.26% | 60.69% | 60.26% | 60.05% |
| InceptionV3 | 59.78% | 59.99% | 59.78% | 59.76% |
| DenseNet121 | 53.28% | 53.62% | 53.28% | 53.28% |

Precision, recall and F1 are weighted averages. Raw numbers: [`results/model_results.csv`](results/model_results.csv).

![ResNet50 confusion matrix](images/resnet50_confusion_matrix.png)

Training curves, confusion matrices and ROC curves for every model are in the notebook outputs. Sample images and predictions have been removed from the outputs because they show people from the licensed dataset.

## Dataset

- **Oulu-CASIA NIR&VIS** facial expression database: 64,912 images across visible-light (VL) and near-infrared (NI) cameras.
- Six emotion classes, roughly balanced (10,431–11,282 images each).
- **Not included in this repository.** The database is distributed by the University of Oulu under a licence agreement, so it can't be redistributed. Request access from its maintainers.

## Method

1. **Data:** image paths and labels collected from the folder structure (label = emotion folder), then split 80 / 10 / 10 into train / validation / test, stratified by emotion.
2. **Pipeline:** `tf.data` with images resized to 160×160, random horizontal flips for training, batching and prefetching; mixed-precision training on GPU.
3. **Models:** MobileNetV2, EfficientNetB0, ResNet50, DenseNet121, InceptionV3 and Xception, each with ImageNet weights, its own preprocessing, global average pooling, dropout (0.3) and a softmax head.
4. **Two-stage fine-tuning:**
   - Stage 1: backbone frozen, head trained for up to 6 epochs (Adam, learning rate 1e-3).
   - Stage 2: last 20 backbone layers unfrozen, up to 4 epochs (learning rate 1e-5).
   - Early stopping, learning-rate reduction on plateau and best-checkpoint saving throughout.
5. **Evaluation:** accuracy, weighted precision / recall / F1, classification report, confusion matrix and one-vs-rest ROC curves per model.

## Evaluation caveat

Oulu-CASIA images are frames taken from video sequences, so each person contributes many near-identical images. The split here is **random at the image level**, which means the same people (and very similar frames) appear in both the training and test sets. This makes the reported accuracy optimistic: it measures how well the models recognise expressions of people they have already seen.

A **subject-independent split**, where test subjects never appear in training (for example with scikit-learn's `GroupShuffleSplit` grouped by subject ID), would give a stricter and more realistic measure of generalisation. This is the main next step, as noted in the dissertation.

## Running the notebook

The notebook was written for Google Colab with a GPU runtime.

1. Request the Oulu-CASIA dataset and upload it to your Google Drive.
2. Open `Machine Learning for emotion recognition.ipynb` in Colab and select a GPU runtime.
3. Update `DATA_ROOT` in section 2 to point to the `OriginalImg` folder in your Drive.
4. Run the cells in order. Each model trains in its own cell, so you can run just the ones you need.

Note: each model's training cell resets the `all_results` list, so the combined results table in section 24 only shows the last model trained. The per-model results above come from each model's own evaluation output.

## Author

**Surya Subramanian**, MSc Advanced Computer Science, University of Strathclyde
[GitHub](https://github.com/SURYA28052003) · [LinkedIn](https://www.linkedin.com/in/surya--subramanian/) · subrasurya2805@gmail.com
