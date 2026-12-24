# Computer Vision Notebooks

Hands-on computer vision work in PyTorch and OpenCV, from the fundamentals to two complete image-classification projects. Every notebook opens in Google Colab (badge at the top of each file).

**Stack:** Python · PyTorch · torchvision · OpenCV · scikit-learn · NumPy · Matplotlib · Google Colab

## Projects
| Notebook | What it does | Result |
|---|---|---|
| [SkyVision_project](SkyVision_project.ipynb) | Weather image classifier (**Cloudy / Rain / Shine / Sunrise**) using transfer learning on **ResNet-18** | **98% validation accuracy** |
| [menu_detector_model](menu_detector_model.ipynb) | Food classifier (hamburger, hot dog, dessert, kebab, **pilaf / osh**) on **MobileNetV2**: upload a photo and get a prediction | ~94% validation accuracy |
| [data_scraping](data_scraping.ipynb) | Builds image datasets automatically with `bing-image-downloader` | — |

## Fundamentals
| Notebook | Topic |
|---|---|
| [cv_opencv](cv_opencv.ipynb) | OpenCV: reading images, video streaming |
| [pytorch](pytorch.ipynb) | Tensors, matrix multiplication, PyTorch basics |
| [matplotlib](matplotlib.ipynb) | Line, bar and 3D plots with NumPy and Matplotlib |

## How the two projects work
- **SkyVision:** images loaded with `ImageFolder` and augmented (random crop, flip), then a pretrained ResNet-18 is fine-tuned; the best epoch is saved and checked with a classification report.
- **Menu detector:** a Food-101 subset loaded with a custom PyTorch `Dataset`, with related classes merged (chocolate cake + cheesecake = dessert), then a pretrained MobileNetV2 is fine-tuned for 10 epochs; the last cell takes an uploaded photo and predicts the dish.

## Run
Open a notebook and click **Open in Colab**. A GPU runtime is recommended for the two projects.

## Screenshots
<!-- TODO: add the training-accuracy chart from SkyVision and a sample prediction from menu_detector -->

## What I learned
Fine-tuning a pretrained model reaches high accuracy without training from scratch, and preparing the dataset (collecting, cleaning, merging classes) matters as much as the model.

See also: [ai_foundation](https://github.com/husseinrakhmat/ai_foundation) (NumPy and pandas basics).
