# AI-Generated Product Image Detection

This project detects whether a product image from an online marketplace is **real** or **AI-generated**. It was built for the DCU CSC1187 Machine Learning assignment (Esty AI-Generated Image Detection Challenge).

## Project Overview
AI tools like Midjourney, DALL-E and Stable Diffusion can now create very realistic product photos. This can mislead buyers and be unfair to honest sellers. This project trains deep learning models to classify each image as:
- **0** = Real image
- **1** = AI-generated image

## Models Used
- **Vision Transformer (ViT-Base/16-224)**, fully fine-tuned
- **EfficientNet-B4**, partially fine-tuned
- **Ensemble** of both models (simple and weighted averaging)

## What the Notebook Does
- Loads and prepares the image dataset
- Applies data augmentation (flip, rotation, colour jitter)
- Fine-tunes ViT and EfficientNet-B4 with PyTorch and timm
- Tests different learning rates, batch sizes and weight decay
- Tunes the classification threshold for the best F1-score
- Combines both models in an ensemble
- Generates the submission CSV files

## Results

| Model | Validation F1 |
|-------|---------------|
| ViT-Base/16-224 | **0.856** |
| EfficientNet-B4 | 0.779 |
| Ensemble (0.8 / 0.2) | 0.773 |

- ViT performed best because it looks at the whole image at once and can spot subtle patterns spread across it.
- The best classification threshold was **0.59** instead of the default 0.5.
- The ensemble did not improve results, because both models made similar mistakes.

## Files
- `Source_code.ipynb`: full code for training and evaluation
- `Final_Esty_Assignment_Report.pdf`: project report

## How to Run
1. Open `Source_code.ipynb` in Google Colab (a GPU runtime is recommended)
2. Add the challenge dataset to your Google Drive and update the dataset path in the notebook
3. Run all cells

## Tools
Python, PyTorch, timm, torchvision, scikit-learn, OpenCV, Pandas, Matplotlib, Google Colab

## Team
- **Kavya Kumar**: ViT training pipeline and hyperparameter experiments
- **Sumukha Sagar**: EfficientNet-B4 and ensemble strategy
