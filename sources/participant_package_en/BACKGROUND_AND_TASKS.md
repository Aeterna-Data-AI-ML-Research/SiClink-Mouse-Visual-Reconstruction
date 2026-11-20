# Chinese Character Image Reconstruction from Mouse Visual Neural Activity

## 1. Background

Vision is a primary way that living organisms perceive the world. Decoding neural activity allows machines to recover information about what an organism sees. Reconstructing an image from neural activity requires a precise mapping between neural responses and image content, with enough detail to recover visual structure from limited observations. This line of research can help explain how the brain represents visual information and inform the development of visual brain-computer interfaces.

SiClink's goal is to bring silicon-based intelligence and biological perception closer together through visual brain-computer interfaces. Decoding what the brain sees is one step toward making it possible to convey images directly to the brain. For this challenge, SiClink recorded neural activity from mice as they viewed images of Chinese characters. Characters share strokes and components, and some differ by only a few local strokes. This makes them suitable for testing whether reconstruction methods recover both overall structure and fine detail.

## 2. Research Questions

**Question 1. Can a model reconstruct characters it has never seen?** The model must apply the relationship it learned between neural responses and character images to characters absent from its training data. This is a zero-shot reconstruction task.

**Question 2. Can a model reconstruct characters from recordings made on a different day?** Neural responses in the same mouse can drift across days, shifting the data distribution between training and testing. A reconstruction method must extract information about visual content that stays reliable across days.

**Question 3. Can a model reconstruct a character from a single trial?** Averaging responses from repeated presentations reduces trial-to-trial variability. Reconstructing an image from one presentation is closer to real-time use and remains challenging.

## 3. Competition Tasks

The organizers provide neural recordings with corresponding Chinese character images for training and validation. The participant package includes open-source data loaders, an example model, and scoring code. Teams use the official data to develop and train methods for three tasks.

1. **Within-session reconstruction of unseen characters.** Evaluate generalization to characters absent from training.
2. **Cross-day reconstruction of seen characters.** Evaluate reconstruction when the same mouse's neural responses were recorded on a different day.
3. **Within-session single-trial reconstruction of seen characters.** Evaluate reconstruction from one presentation.

The data splits and reproducible evaluation procedure provide a common basis for comparing methods on unseen characters and on recordings across days.

## 4. Who Can Participate

The challenge is open to researchers in neuroscience, artificial intelligence, and brain-computer interfaces. Teams from universities, research institutions, and companies are welcome, along with undergraduate and graduate students interested in neuroscience, image generation, or brain-computer interfaces. By sharing data and evaluating methods on the same tasks, we aim to advance accurate visual reconstruction that generalizes to new characters and recordings made on different days. This work supports the longer-term goal of conveying images directly to the brain.
