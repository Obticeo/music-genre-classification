# Messy Mashup: Music Genre Classification

## Overview

Messy Mashup is a deep learning project built for a 10-class music genre classification task.

The main challenge is to identify the genre of an audio track even when it contains mixed instruments, background sounds, noise, and other distortions.

Instead of relying only on the original audio samples, I created additional synthetic mashups using individual instrument stems. I then experimented with different deep learning architectures and fine-tuned a pretrained Audio Spectrogram Transformer (AST).

The project was developed using **Python and PyTorch**, with **Weights & Biases (W&B)** for experiment tracking.

## Objective

Build a model that can classify audio into one of the following 10 genres:

- Blues
- Classical
- Country
- Disco
- Hip-hop
- Jazz
- Metal
- Pop
- Reggae
- Rock

## 1. Dataset Exploration and Preparation

The original dataset contains music tracks separated into four stems:

- Vocals
- Drums
- Bass
- Other instruments

It also includes the ESC-50 environmental sound dataset, which was used to introduce background noise into generated audio.

I explored the dataset and worked on creating synthetic training samples to make the models more robust.

## 2. Synthetic Mashup Generation

I developed three versions of a mashup generation pipeline. Each version introduced additional variations to make the training data more challenging.

### Version 1: Basic Mashups

- Selected four different songs from the same genre.
- Took one instrument stem from each song.
- Combined vocals, drums, bass, and other instruments into one audio track.
- Added random environmental noise.
- Applied RMS normalization to control audio volume.

### Version 2: Tempo-Aligned Mashups

The second version introduced better mixing:

- Estimated the tempo of each selected stem.
- Aligned the stems around a reference tempo.
- Applied random gain changes.
- Added environmental noise at different positions and strengths.
- Used peak normalization to control the final audio level.

### Version 3: Adversarial Mashups

The third version introduced more difficult audio variations:

- Randomly changed the playback speed of individual stems.
- Applied random gain changes.
- Randomly removed some stems during mixing.
- Added multiple environmental noise segments.
- Used stronger noise levels to create more challenging samples.

These versions helped create training data with different levels of complexity.

## 3. Model Experiments

I experimented with multiple neural network architectures to understand how different approaches handled audio classification.

### CNN

Convolutional Neural Networks were explored for learning useful patterns from audio representations.

The audio was converted into Mel spectrograms, allowing the model to learn frequency and time-related patterns.

### BiRNN

Bidirectional recurrent networks were explored to capture sequential information from audio features.

Processing information in both directions helps the model learn patterns from different parts of an audio sequence.

### CRNN: CNN + BiGRU + Attention

I combined convolutional and recurrent layers into a CRNN architecture.

The model consists of:

1. **CNN layers:** Extract features from Mel spectrograms.
2. **Bidirectional GRU:** Learn sequential patterns from the extracted features.
3. **Attention layer:** Assign different importance to different time steps.
4. **Fully connected layers:** Produce predictions for the 10 genres.

The model was trained using PyTorch Lightning with Cross-Entropy Loss and label smoothing.

### ResNet50

I also experimented with a pretrained ResNet50 model.

- Converted audio into Mel spectrograms.
- Used three-channel input to match the ResNet architecture.
- Applied SpecAugment during training.
- Used pretrained weights and fine-tuned the model for the 10 genres.
- Used dropout and weight decay to help control overfitting.

### Audio Spectrogram Transformer (AST)

I fine-tuned the pretrained `MIT/ast-finetuned-audioset-10-10-0.4593` model for the classification task.

The AST model works directly with audio spectrogram representations.

The preprocessing pipeline included:

- Resampling audio to 16 kHz.
- Cropping or padding audio to 10 seconds.
- Extracting AST input features.
- Applying frequency masking and time masking during training.

## 4. AST Training Strategy

I used a three-stage training approach to gradually adapt the pretrained AST model to the generated dataset.

### Stage 1

- Started with pretrained AST weights.
- Froze the backbone for the initial training period.
- Trained the classification head before allowing the backbone to update.
- Used AdamW, cosine learning-rate scheduling, and early stopping.

### Stage 2

- Continued training from the previous checkpoint.
- Used the updated mashup dataset.
- Reduced the learning rate to make smaller adjustments to the pretrained model.
- Monitored validation Macro-F1 and saved the best checkpoint.

The referenced Stage 2 checkpoint achieved a **97.65% validation Macro-F1**.

### Stage 3

- Continued fine-tuning from the Stage 2 checkpoint.
- Used more challenging adversarial mashups.
- Applied a smaller learning rate.
- Used early stopping and model checkpointing to monitor performance.

The notebook references a Stage 3 checkpoint with a **92.64% validation Macro-F1**.

## 5. Training and Experiment Tracking

I used PyTorch Lightning to organise model training and validation.

The training setup included:

- AdamW optimizer.
- Cosine learning-rate scheduling.
- Cross-Entropy Loss with label smoothing.
- Early stopping based on validation Macro-F1.
- Model checkpointing to save the best-performing weights.
- Mixed-precision training to reduce memory usage.
- Gradient clipping to help stabilise training.

### Weights & Biases

I integrated Weights & Biases (W&B) with PyTorch Lightning to track experiments.

It was used to monitor:

- Training loss.
- Validation loss.
- Validation Macro-F1.
- Learning rate.
- Training progress across different runs.

This made it easier to compare experiments and monitor model performance during training.

## 6. Final Inference Pipeline

For final predictions, I used the AST model and a multi-crop inference approach.

Instead of making a prediction from only one part of an audio track:

1. Loaded the audio and resampled it to 16 kHz.
2. Divided the audio into three 10-second segments.
3. Extracted AST features from each segment.
4. Passed all segments through the trained model.
5. Combined the prediction probabilities using a geometric-mean approach.
6. Selected the genre with the highest combined score.

I also experimented with combining the Stage 2 and Stage 3 model checkpoints by averaging their weights.

Finally, the predicted genres were mapped back to their class names and saved in the required CSV submission format.

## 7. Technologies Used

| Category | Technologies |
|---|---|
| Language | Python |
| Deep Learning | PyTorch, PyTorch Lightning |
| Audio Processing | Librosa, SoundFile, Torchaudio |
| Model Architectures | CNN, BiGRU, CRNN, ResNet50, AST |
| Pretrained Models | Hugging Face Transformers |
| Experiment Tracking | Weights & Biases |
| Data Processing | NumPy, Pandas |
| Parallel Processing | Joblib |
| Dataset and Model Management | Kaggle, KaggleHub |

## Key Takeaways

Through this project, I gained practical experience in:

- Building synthetic datasets for audio classification.
- Working with audio signals and Mel spectrograms.
- Implementing and experimenting with different neural network architectures.
- Fine-tuning pretrained transformer models using PyTorch.
- Using staged training and data augmentation to improve model robustness.
- Tracking and comparing experiments using Weights & Biases.
- Building an end-to-end deep learning pipeline, from data preparation to final predictions.
