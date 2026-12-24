# 🍎 Robust Deep Learning-Based Fruit Ripeness Detection in Uncontrolled Environments

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
  <img src="https://img.shields.io/badge/YOLO-Object%20Detection-00A3E0?style=for-the-badge">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white">
  <img src="https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white">
  <img src="https://img.shields.io/badge/LaTeX-Documentation-008080?style=for-the-badge&logo=latex&logoColor=white">
</p>

<p align="center">
  <b>Fruit Detection • Ripeness Classification • Quantity Estimation • Smart Agriculture</b>
</p>

---

## 📌 Project Overview

This project presents a computer vision-based approach for automatic fruit detection, ripeness classification and quantity estimation in uncontrolled agricultural environments using Machine Learning (ML) and Deep Learning (DL) techniques.

Traditional fruit ripeness assessment relies heavily on manual inspection, which can be time-consuming, labour-intensive and inconsistent. This project investigates automated approaches that can identify fruits, determine their maturity stages and estimate fruit quantities under varying environmental conditions.

The project compares multiple machine learning classifiers, convolutional neural networks and object detection architectures using two real-world agricultural datasets.

The system addresses challenges such as varying illumination, complex backgrounds, partial occlusion, overlapping fruits, class imbalance and differences in fruit appearance.

---

## 📑 Table of Contents

- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [Datasets](#datasets)
- [Dataset Preprocessing and Balancing](#dataset-preprocessing-and-balancing)
- [System Architecture](#system-architecture)
- [Models Implemented](#models-implemented)
- [Technologies Used](#technologies-used)
- [Training Configuration](#training-configuration)
- [Performance Evaluation](#performance-evaluation)
- [Experimental Results](#experimental-results)
- [Repository Structure](#repository-structure)
- [Installation and Execution](#installation-and-execution)
- [Model Inference](#model-inference)
- [Applications](#applications)
- [Limitations](#limitations)
- [Future Scope](#future-scope)
- [Project Team](#project-team)
- [Acknowledgements](#acknowledgements)

---

## Problem Statement

Accurate fruit detection and ripeness classification are essential for agricultural automation, harvesting decisions and yield estimation.

However, real-world agricultural environments introduce several challenges.

- Uneven illumination and shadows
- Variations in weather conditions
- Partial occlusion caused by leaves and branches
- Overlapping and densely distributed fruits
- Similar visual characteristics across different maturity stages
- Complex natural backgrounds
- Unequal distribution of fruit classes
- Variations in fruit size, colour, shape and orientation

This project investigates the effectiveness of different ML and DL architectures in addressing these challenges through automated fruit localisation, maturity assessment and quantity estimation.

---

## Project Objectives

- Develop an automated fruit detection system using computer vision.
- Classify fruits according to their ripeness stages.
- Detect multiple fruits within a single image.
- Estimate fruit quantities using object detection.
- Improve dataset quality through preprocessing and annotation validation.
- Reduce class imbalance through downsampling and data augmentation.
- Compare traditional machine learning and deep learning architectures.
- Evaluate different YOLO architectures under uncontrolled environmental conditions.
- Analyse model performance using multiple evaluation metrics.
- Support future development of intelligent agricultural monitoring systems.

---

## Key Features

- 🍎 Multi-fruit detection
- 🟢 Fruit ripeness classification
- 🔢 Automated fruit counting
- 🌦️ Environmental condition analysis
- 📦 Bounding box localisation
- ⚖️ Dataset balancing
- 🖼️ Image augmentation
- 🔍 Annotation verification
- 🧠 Multiple ML and DL architectures
- ⚡ GPU-accelerated training
- 📊 Comparative performance analysis
- 📈 Training and validation visualisation
- 💾 Model checkpoint management

---

## Datasets

Two publicly available agricultural datasets are used in this project to evaluate fruit detection and ripeness classification under different environmental conditions.

### 1. CDFRB Dataset

**Comprehensive and Diverse Fruit Ripeness Benchmark**

The CDFRB dataset contains fruit images collected from multiple agricultural sources with annotations representing different fruit varieties and maturity stages.

It supports multi-class fruit detection and ripeness classification.

🔗 **Dataset Link:** [CDFRB – GitHub Repository](https://github.com/zxr0826/CDFRB)

| Parameter | Details |
|---|---|
| Dataset Name | CDFRB |
| Fruit Categories | 12 |
| Original Classes | 36 |
| Images in Downloaded Copy | 18,789 |
| Annotated Objects | 127,016 |
| Annotation Format | YOLO |
| Selected Fruit Categories | 11 |
| Selected Classes | 33 |
| Primary Task | Fruit Detection and Ripeness Classification |

#### Original Dataset Distribution

| Split | Images | Annotated Objects |
|---|---:|---:|
| Training | 14,082 | 95,004 |
| Validation | 2,489 | 18,661 |
| Testing | 2,218 | 13,351 |
| **Total** | **18,789** | **127,016** |

The published benchmark reports 18,788 images, while the downloaded copy inspected during this project contained 18,789 images.

#### Ripeness Categories

Depending on the fruit variety, the dataset includes maturity stages such as:

- Unripe
- Semi-ripe
- Ripe
- Overripe
- Growing
- Dry

The original fruit-specific class labels are retained for the corresponding classification experiments.

---

### 2. Oranges in the Field Dataset

The Oranges in the Field dataset contains annotated orange images captured under different lighting, weather and environmental conditions.

It is used to evaluate the robustness of object detection models under realistic agricultural conditions.

🔗 **Dataset Link:** [Oranges in the Field – Mendeley Data](https://data.mendeley.com/datasets/93f32zgkxz/1)

**DOI:** [10.17632/93f32zgkxz.1](https://doi.org/10.17632/93f32zgkxz.1)

| Parameter | Details |
|---|---|
| Dataset Name | Oranges in the Field |
| Original Images Scanned | 5,025 |
| Selected Images | 3,972 |
| Object Classes | 1 |
| Environmental Conditions | 9 |
| Balanced Images | 4,725 |
| Primary Task | Orange Detection and Counting |

#### Environmental Conditions

| Condition Code | Environmental Condition |
|---|---|
| AC_CLIP_AFT_CLO | Afternoon Cloudy |
| AR_CLIP_AFT_RAI | Afternoon Rainy |
| AS_CLIP_AFT_SUN | Afternoon Sunny |
| EC_CLIP_EVE_CLO | Evening Cloudy |
| ES_CLIP_EVE_SUN | Evening Sunny |
| IN_CLIP_INDOOR | Indoor |
| MC_CLIP_MOR_CLO | Morning Cloudy |
| MS_CLIP_MOR_SUN | Morning Sunny |
| NI_CLIP_NIGHT | Night |

> **Note:** Both datasets must be downloaded separately and configured in the Jupyter Notebook before execution.

---

## Dataset Preprocessing and Balancing

Data preprocessing is performed to improve dataset quality, reduce imbalance and prepare the images for model training.

### 1. Data Validation

- Image readability verification
- Missing annotation detection
- Image and label pairing
- Bounding box validation
- Class ID verification
- Invalid coordinate identification
- Image distribution analysis
- Object distribution analysis

### 2. Image Preprocessing

- Image resizing
- Pixel normalisation
- Bounding box coordinate correction
- Image format consistency
- Model-specific input preparation

### 3. Data Augmentation

Data augmentation is applied to increase the representation of minority classes and environmental conditions.

The techniques include:

- Horizontal flipping
- Random brightness adjustment
- Random contrast adjustment
- Colour variation
- Bounding box transformation

### 4. Downsampling

Majority classes and overrepresented environmental conditions are reduced by selecting a controlled subset of their original images.

This reduces the dominance of frequently occurring categories during training.

### 5. Dataset Balancing

A combination of downsampling and augmentation is used to improve the distribution of images across classes and environmental conditions.

#### Dataset Comparison Before and After Balancing

| Dataset | Selected Classes | Before Balancing | After Balancing |
|---|---:|---:|---:|
| CDFRB | 33 | 10,489 | 11,207 |
| Oranges in the Field | 1 | 3,972 | 4,725 |
| **Total** | — | **14,461** | **15,932** |

These figures represent the balancing stage described in the project report.

#### Balancing Targets

| Dataset | Target |
|---|---|
| CDFRB | 500–550 images per selected class |
| Oranges in the Field | 525 images per environmental condition |

CDFRB contains multiple objects and classes within individual images. Therefore, the sum of class-wise image counts can exceed the number of unique images.

#### Orange Dataset Balancing

| Environmental Condition | Original Images | Balanced Images |
|---|---:|---:|
| Afternoon Cloudy | 1,082 | 525 |
| Afternoon Rainy | 13 | 525 |
| Afternoon Sunny | 625 | 525 |
| Evening Cloudy | 34 | 525 |
| Evening Sunny | 224 | 525 |
| Indoor | 57 | 525 |
| Morning Cloudy | 126 | 525 |
| Morning Sunny | 1,715 | 525 |
| Night | 96 | 525 |
| **Total** | **3,972** | **4,725** |

### 6. Dataset Splitting

The prepared datasets are divided into:

- **Training Set:** Used to learn model parameters.
- **Validation Set:** Used to monitor model performance and select configurations.
- **Testing Set:** Used to evaluate performance on held-out images.

Related original and augmented images are grouped during splitting to reduce data leakage.

---

## System Architecture

The project follows a multi-stage computer vision pipeline.

```mermaid
flowchart TD
    A[Dataset Collection] --> B[CDFRB Dataset]
    A --> C[Oranges in the Field]

    B --> D[Data Validation and Preprocessing]
    C --> D

    D --> E[Downsampling and Data Augmentation]
    E --> F[Dataset Balancing]
    F --> G[Training, Validation and Testing Split]

    G --> H[Feature Extraction]
    G --> I[Deep Learning and Object Detection]

    H --> J[MobileNetV2 Features]
    J --> K[SVM, KNN, MLP and Random Forest]

    I --> L[YOLO Architectures]
    I --> M[EfficientDet-D0]
    I --> N[Mask R-CNN]
    I --> O[MobileNetV2 Classifier]

    K --> P[Performance Evaluation]
    L --> P
    M --> P
    N --> P
    O --> P

    P --> Q[Comparative Analysis]
    Q --> R[Fruit Detection]
    Q --> S[Ripeness Classification]
    Q --> T[Quantity Estimation]
```

---

## Models Implemented

The project investigates 13 model configurations across machine learning, deep learning and object detection approaches.

### Machine Learning Models

| Model | Description |
|---|---|
| Support Vector Machine (SVM) | Classification using decision boundaries in feature space |
| K-Nearest Neighbours (KNN) | Classification based on neighbouring feature vectors |
| Multi-Layer Perceptron (MLP) | Neural network-based feature classification |
| Random Forest | Ensemble classification using multiple decision trees |

### Deep Learning Models

| Model | Description |
|---|---|
| MobileNetV2 | Lightweight CNN for feature extraction and image classification |
| EfficientDet-D0 | Object detector using multi-scale feature fusion |
| Mask R-CNN | Two-stage detection architecture supporting instance segmentation |

### YOLO Architectures

| Model | Application |
|---|---|
| YOLOv8 | Fruit Detection and Localisation |
| YOLOv9 | Comparative Object Detection |
| YOLOv10 | End-to-End Object Detection |
| YOLOv11 | Multi-Class Fruit Detection |
| YOLOv12 | Fruit Detection, Ripeness Classification and Counting |
| YOLO26 | Comparative Object Detection |

### Feature Extraction

MobileNetV2 is used to extract feature vectors from fruit image crops for machine learning classification.

The extracted features are provided to:

- SVM
- KNN
- MLP
- Random Forest

### Object Detection

Object detection architectures process complete images and predict:

- Bounding box coordinates
- Fruit class labels
- Ripeness stages where available
- Confidence scores
- Number of detected fruits

---

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Object Detection | Ultralytics YOLO, EfficientDet, Mask R-CNN |
| Machine Learning | Scikit-learn |
| Computer Vision | OpenCV |
| Image Processing | Pillow |
| Data Augmentation | Albumentations |
| Numerical Computing | NumPy, SciPy |
| Data Analysis | Pandas |
| Data Visualisation | Matplotlib |
| Model Evaluation | PyCOCOTools, Scikit-learn |
| GPU Acceleration | NVIDIA CUDA |
| Development Environment | Jupyter Notebook |
| Documentation | LaTeX, Overleaf |
| Version Control | Git, GitHub |

---

## Training Configuration

### YOLO Training Parameters

| Hyperparameter | Value |
|---|---|
| Primary Model | YOLOv12n |
| Initial Weights | yolo12n.pt |
| Maximum Epochs | 100 |
| Image Size | 640 × 640 |
| Batch Size | 4 |
| Random Seed | 42 |
| Confidence Threshold | 0.25 |
| IoU Matching Threshold | 0.50 |
| Device | CUDA GPU |

### Model-Specific Configurations

| Model | Input Resolution | Maximum Epochs | Learning Rate |
|---|---|---:|---:|
| MobileNetV2 | 224 × 224 | 100 | 0.0001 |
| EfficientDet-D0 | 512 × 512 | 100 | 0.0001 |
| Mask R-CNN | 512 × 512 | 100 | 0.0001 |
| MLP | Extracted Features | 100 | 0.0001 |
| YOLOv12n | 640 × 640 | 100 | Model Configuration |

Training parameters may vary between individual experiments depending on the architecture and available GPU resources.

---

## Performance Evaluation

The implemented models are evaluated using multiple performance metrics.

| Metric | Description |
|---|---|
| Accuracy | Proportion of correct classification predictions |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual positive instances correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| MCC | Matthews Correlation Coefficient |
| mAP | Mean Average Precision |
| FPR | False Positive Rate |
| IoU | Intersection over Union |
| Confusion Matrix | Class-wise prediction analysis |

### Accuracy

$$
Accuracy = \frac{TP+TN}{TP+TN+FP+FN}
$$

### Precision

$$
Precision = \frac{TP}{TP+FP}
$$

### Recall

$$
Recall = \frac{TP}{TP+FN}
$$

### F1-Score

$$
F1 = 2 \times \frac{Precision \times Recall}{Precision+Recall}
$$

### Matthews Correlation Coefficient

$$
MCC = \frac{TP \times TN-FP \times FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}
$$

### False Positive Rate

$$
FPR = \frac{FP}{FP+TN}
$$

### Intersection over Union

$$
IoU = \frac{Area\ of\ Intersection}{Area\ of\ Union}
$$

Where:

- **TP** = True Positive
- **TN** = True Negative
- **FP** = False Positive
- **FN** = False Negative

Classification metrics and bounding box detection metrics are evaluated separately because they measure different tasks.

---

## Experimental Results

### YOLOv12 Detection Results – Oranges in the Field

The following results are calculated using the held-out orange detection counts documented in the project report.

| Evaluation Parameter | Result |
|---|---:|
| Test Images | 211 |
| Ground Truth Oranges | 1,152 |
| Correct Detections | 877 |
| Missed Detections | 275 |
| False Positive Detections | 171 |
| Total Predicted Oranges | 1,048 |
| **Precision** | **83.68%** |
| **Recall** | **76.13%** |
| **F1-Score** | **79.73%** |
| **Detection Accuracy** | **66.29%** |

Detection accuracy is calculated using:

$$
Detection\ Accuracy = \frac{TP}{TP+FP+FN}
$$

### Comparative Results

The evaluation notes provide the following task-specific accuracy values.

| Model | Task | CDFRB | Oranges in the Field |
|---|---|---:|---:|
| MLP | Crop Classification | 85.88% | 92.58% |
| YOLOv12 | Object Detection | 61.62% | 66.29% |

> **Evaluation Note:** The project report identifies inconsistencies between some comparison tables and evaluation notes. The values above follow the task-specific evaluation notes. The orange YOLOv12 detection results can be independently recalculated from the available TP, FP and FN counts. Additional saved predictions are required to verify the remaining results.

### Performance Visualisation

The project includes comparative visualisations of:

- Training accuracy
- Validation accuracy
- Training loss
- Validation loss
- Model-wise performance
- Dataset-wise performance
- Class distribution
- Dataset balancing
- Detection performance

Some comparison plots are illustrative. Original training logs should be used to establish convergence and checkpoint performance.

Detailed experimental findings and comparative tables are available in the project report.

📄 [View Complete Project Report](./report-pages.pdf)

---

## Repository Structure

After extracting the project archive, the repository contains the following files.

```text
Minor-Project-Group-D209/
│
├── Code.ipynb
├── main.tex
├── editable.tex
├── artwork.pdf
├── report-pages.pdf
├── README.txt
└── README.md
```

| File | Description |
|---|---|
| `Code.ipynb` | Complete Jupyter Notebook containing project implementation and experiments |
| `main.tex` | LaTeX file for reproducing the original report layout |
| `editable.tex` | Editable LaTeX reconstruction of the project report |
| `artwork.pdf` | Supporting graphical elements for the editable report |
| `report-pages.pdf` | Project report containing methodology, results and references |
| `README.txt` | Instructions for compiling the LaTeX project |
| `README.md` | GitHub project documentation |

The datasets and trained model checkpoints are not included in this archive and must be obtained or generated separately.

---

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

Alternatively, download the repository as a ZIP file and extract it.

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
```

Install PyTorch and Torchvision using a build compatible with your system and CUDA version.

[Official PyTorch Installation Guide](https://pytorch.org/get-started/locally/)

```bash
pip install torch torchvision
```

Install the remaining dependencies.

```bash
pip install ultralytics
pip install numpy pandas scipy
pip install matplotlib
pip install scikit-learn
pip install opencv-python
pip install pillow
pip install albumentations
pip install effdet timm
pip install pycocotools
pip install tqdm pyyaml
pip install joblib lxml
pip install jupyter notebook
```

### Step 4: Download the Datasets

Download and extract both datasets.

1. [CDFRB Dataset](https://github.com/zxr0826/CDFRB)
2. [Oranges in the Field Dataset](https://data.mendeley.com/datasets/93f32zgkxz/1)

### Step 5: Configure Dataset Directories

The expected dataset structure is shown below.

#### CDFRB Dataset

```text
CDFRB/
├── classes.txt
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

#### Oranges in the Field Dataset

```text
Oranges in the field/
├── AC_CLIP_AFT_CLO/
├── AR_CLIP_AFT_RAI/
├── AS_CLIP_AFT_SUN/
├── EC_CLIP_EVE_CLO/
├── ES_CLIP_EVE_SUN/
├── IN_CLIP_INDOOR/
├── MC_CLIP_MOR_CLO/
├── MS_CLIP_MOR_SUN/
└── NI_CLIP_NIGHT/
```

Each environmental condition directory should contain its corresponding images and annotations.

### Step 6: Update File Paths

Open `Code.ipynb` and modify the dataset and output paths according to your local system.

```python
from pathlib import Path

CDFRB_ROOT = Path(r"D:\Datasets\CDFRB")

ORANGE_ROOT = Path(
    r"D:\Datasets\Oranges in the field"
)

WORK = Path(r"D:\Fruit_Project\full_training_work")

RESULTS = Path(r"D:\Fruit_Project\full_training_results")

WORK.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
```

Search the remaining notebook cells for machine-specific absolute paths and update them where necessary.

> **Important:** Use dedicated working directories. Some preprocessing cells remove and recreate generated dataset folders and caches. Keep the original datasets in separate directories.

### Step 7: Verify GPU Availability

```python
import torch

print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("CUDA GPU not detected")
```

Several training sections explicitly use `cuda:0`. A CUDA-compatible NVIDIA GPU is recommended. CPU execution requires modifying the relevant device settings.

### Step 8: Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
Code.ipynb
```

Execute the required notebook sections in sequence.

1. Import libraries and configure paths.
2. Verify dataset availability.
3. Analyse dataset distributions.
4. Validate images and annotations.
5. Perform downsampling and augmentation.
6. Prepare balanced datasets.
7. Generate training, validation and testing splits.
8. Prepare dataset configuration files.
9. Extract MobileNetV2 features.
10. Train machine learning classifiers.
11. Train deep learning and object detection models.
12. Evaluate model performance.
13. Generate predictions.
14. Generate comparative tables and graphs.

Review model-specific configuration and checkpoint cells before rerunning training experiments.

---

## Model Inference

After training a YOLO model, the generated `best.pt` checkpoint can be used for fruit detection.

### Load a Trained Model

```python
from ultralytics import YOLO

model = YOLO("path/to/best.pt")
```

### Perform Image Prediction

```python
results = model.predict(
    source="sample_image.jpg",
    imgsz=640,
    conf=0.25,
    save=True
)
```

### Display Detection Results

```python
for result in results:
    result.show()
```

### Fruit Quantity Estimation

```python
from ultralytics import YOLO

model = YOLO("path/to/best.pt")

results = model.predict(
    source="sample_image.jpg",
    conf=0.25
)

for result in results:
    print("Total Fruits Detected:", len(result.boxes))
```

### Class-Wise Fruit Counting

```python
from collections import Counter
from ultralytics import YOLO

model = YOLO("path/to/best.pt")

results = model.predict(
    source="sample_image.jpg",
    conf=0.25
)

for result in results:
    class_ids = result.boxes.cls.cpu().tolist()

    fruit_counts = Counter(
        result.names[int(class_id)]
        for class_id in class_ids
    )

    for fruit, count in fruit_counts.items():
        print(f"{fruit}: {count}")
```

### Example Output

```text
Apple_Ripe: 5
Apple_Unripe: 3
Apple_Overripe: 2

Total Fruits Detected: 10
```

The example is illustrative. Actual class names and predictions depend on the trained checkpoint.

---

## Generated Outputs

Depending on the selected experiment, the notebook generates:

- Balanced image datasets
- Updated annotation files
- Dataset configuration files
- Dataset distribution reports
- Extracted feature vectors
- Trained model checkpoints
- Prediction images
- Bounding box visualisations
- Classification evaluation reports
- Performance comparison tables
- Accuracy and loss graphs
- CSV result files

---

## Applications

The proposed system can support various smart agriculture applications.

- Automated fruit harvesting
- Precision agriculture
- Fruit maturity assessment
- Agricultural yield estimation
- Orchard monitoring
- Automated fruit sorting
- Fruit quality inspection
- Agricultural robotics
- Smart farming systems
- Supply chain and inventory management
- Reduction of post-harvest losses

---

## Limitations

- Similar visual characteristics between adjacent ripeness stages.
- Reduced detection performance under severe occlusion.
- Difficulty detecting small and densely overlapping fruits.
- Limited independent images for certain environmental conditions.
- High computational requirements for training multiple architectures.
- Dependence on the quality of bounding box annotations.
- Augmented images cannot fully replace independently collected field images.
- Colour-based maturity assessment may be affected by illumination.
- Additional experiment records are required to resolve discrepancies in some reported metrics.
- Fruit counting accuracy depends on successful object localisation.

---

## Future Scope

- Real-time fruit detection using live camera feeds.
- Deployment on Raspberry Pi and NVIDIA Jetson devices.
- Integration with IoT-based agricultural monitoring systems.
- Development of mobile and web-based applications.
- Evaluation of additional YOLO architectures.
- Transformer-based fruit detection.
- Improved detection of heavily occluded fruits.
- Integration of object tracking for video-based fruit counting.
- Fruit disease and defect identification.
- Expansion to additional fruit varieties and maturity stages.
- Integration with robotic harvesting systems.
- Model optimisation through pruning and quantisation.
- Collection of additional real-world agricultural images.
- Reproducible experiment tracking and automated metric verification.

---

## Project Report

The complete project report contains the following sections:

- Abstract
- Introduction
- Problem Statement
- Research Objectives
- Literature Review
- Research Gaps
- Dataset Description
- System Architecture
- Data Preprocessing
- Research Methodology
- Model Implementation
- Experimental Setup
- Performance Evaluation
- Results and Discussion
- Conclusion and Future Scope
- References
- Appendix

📄 **[View Project Report](./report-pages.pdf)**

📓 **[View Complete Implementation](./Code.ipynb)**

📝 **[View LaTeX Source Code](./editable.tex)**

---

## Project Team

### Group D209

| Name | Responsibility | Contribution |
|---|---|---:|
| Vivek Gope | ML and DL Model Development | 25% |
| Subhrajeet Mohanty | YOLO Model Development and Training | 25% |
| Shaktideep Nanda | Performance Evaluation and Analysis | 25% |
| Priyanshu Kumar Sahoo | Dataset Collection and Preprocessing | 25% |

### Individual Contributions

#### Vivek Gope

- Feature extraction using MobileNetV2.
- Implementation of SVM, KNN, MLP and Random Forest.
- Implementation of MobileNetV2, EfficientDet-D0 and Mask R-CNN.
- Model optimisation and validation.

#### Subhrajeet Mohanty

- Implementation of different YOLO architectures.
- Hyperparameter selection and model training.
- GPU-based training and checkpoint management.
- Fruit detection, ripeness classification and quantity estimation.


#### Shaktideep Nanda

- Model testing and performance evaluation.
- Calculation of accuracy, precision, F1-score, MCC, mAP and FPR.
- Comparative analysis of different architectures.
- Performance visualisation and result interpretation.

#### Priyanshu Kumar Sahoo

- Dataset collection and analysis.
- Image preprocessing and annotation verification.
- Dataset balancing using downsampling and augmentation.
- Dataset splitting and data leakage prevention.

The contribution percentages represent the proposed equal allocation of project responsibilities.

---

## Academic Information

| Particulars | Details |
|---|---|
| Project Type | Minor Project |
| Course | Machine Learning Projects with Python |
| Course Code | CSE4192 |
| Programme | B.Tech |
| Branch | CSE (AI & ML) |
| Section | 23412D2 |
| Group Number | D209 |
| Department | Computer Science and Engineering |
| Institute | Institute of Technical Education and Research (ITER) |
| University | Siksha 'O' Anusandhan (Deemed to be University) |
| Location | Bhubaneswar, Odisha, India |
| Academic Year | 2026–2027 |

### Project Supervisor

**Shantilata Palei**  
Assistant Professor  
Centre for Artificial Intelligence & Machine Learning  
Department of Computer Science & Engineering  
ITER, Siksha 'O' Anusandhan  
Bhubaneswar, Odisha, India

---

## References and Resources

- [CDFRB Dataset](https://github.com/zxr0826/CDFRB)
- [Oranges in the Field Dataset](https://data.mendeley.com/datasets/93f32zgkxz/1)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [Ultralytics Documentation](https://docs.ultralytics.com/)
- [PyTorch](https://pytorch.org/)
- [Torchvision](https://pytorch.org/vision/stable/index.html)
- [Scikit-learn](https://scikit-learn.org/)
- [OpenCV](https://opencv.org/)
- [Albumentations](https://github.com/albumentations-team/albumentations)
- [EfficientDet](https://github.com/rwightman/efficientdet-pytorch)
- [COCO Evaluation Metrics](https://cocodataset.org/#detection-eval)
- [Jupyter Notebook](https://jupyter.org/)

The complete bibliography is available in the project report.

---

## Acknowledgements

We express our sincere gratitude to our project supervisor, **Shantilata Palei**, for her continuous guidance, valuable suggestions and support throughout the development of this project.

We also thank the Department of Computer Science and Engineering, ITER, Siksha 'O' Anusandhan, for providing the academic environment and resources required to complete this work.

We acknowledge the researchers and contributors who made the CDFRB and Oranges in the Field datasets publicly available, along with the developers of the open-source libraries and frameworks used in this project.

---

## License and Usage

This repository was developed for academic and research purposes.

The datasets, pretrained model weights, libraries and external resources used in this project remain subject to their respective licences and usage conditions.

Please acknowledge the original authors and dataset providers when referencing this work.

---

## Contact

**Subhrajeet Mohanty**

- GitHub: [Subhrajeet-21](https://github.com/Subhrajeet-21)
- LinkedIn: [Subhrajeet Mohanty](https://www.linkedin.com/in/subhrajeet-mohanty4123089/)

---

<p align="center">
  <b>Developed by Group D209</b>
  <br>
  Department of Computer Science & Engineering (AI & ML)
  <br>
  ITER, Siksha 'O' Anusandhan
  <br><br>
  ⭐ If you find this project useful, consider giving it a star!
</p>
