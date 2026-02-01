# Pattern Recognition Project: Bears vs. Pandas Classification

## 📋 Project Overview

This project implements a machine learning pipeline to classify images of **bears** and **pandas** using texture-based feature extraction. The system uses Gray-Level Co-occurrence Matrix (GLCM) analysis to extract meaningful texture features from preprocessed images, followed by classification and evaluation.

## 🎯 Objective

Develop an automated image classification system that can accurately distinguish between bears and pandas using computer vision and machine learning techniques.

## 📁 Project Structure

```
pattern recognition project/
├── pattern recognition project.ipynb  # Main notebook with the complete pipeline
├── PandasBears/                       # Dataset directory
│   ├── Train/
│   │   ├── Bears/                     # Training images of bears
│   │   └── Pandas/                    # Training images of pandas
│   └── Test/
│       ├── Bears/                     # Test images of bears
│       └── Pandas/                    # Test images of pandas
└── README.md                          # This file
```

## 🔍 Pipeline Overview

### 1. **Data Preprocessing**

- **Image Loading**: Reads images from organized train/test directories
- **Format Conversion**: Converts images to grayscale for consistent processing
- **Resizing**: Standardizes all images to 150×150 pixels
- **Contrast Enhancement**: Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) to improve image quality
- **Normalization**: Normalizes pixel values to [0, 1] range

### 2. **Data Preparation**

- **Label Encoding**: Converts string labels (Bears/Pandas) to integer format
- **Data Shuffling**: Randomly shuffles training data to reduce order bias
- **DataFrame Conversion**: Organizes data into pandas DataFrames for easier manipulation

### 3. **Feature Extraction**

- **GLCM Analysis**: Extracts Gray-Level Co-occurrence Matrix texture features
- **Texture Features**: Computes six key texture descriptors:
  - **Contrast**: Measures local variations in the image
  - **Dissimilarity**: Similar to contrast but with different weighting
  - **Homogeneity**: Measures the closeness of the distribution
  - **Energy**: Measures the uniformity of gray-level distribution
  - **Correlation**: Measures linear dependency between pixels
  - **ASM**: Angular Second Moment, measures texture uniformity

### 4. **Classification & Evaluation**

- Trains classification models on extracted features
- Evaluates performance on test set
- Generates performance metrics and visualizations

## 🛠️ Key Functions

### `load_dataset(path)`

Loads images from the directory structure and returns train/test splits with labels.

### `prepare_data(dataset, image_size=(150, 150))`

Preprocesses images: converts to grayscale, resizes, applies CLAHE, and normalizes.

### `encode_labels(prepared_data)`

Encodes string labels to integers using scikit-learn's LabelEncoder.

### `shuffle_data(prepared_data, seed=None)`

Randomly shuffles training data while maintaining image-label associations.

### `convert_to_dataframe(prepared_data)`

Converts preprocessed data into pandas DataFrames for analysis.

### `extract_glcm_features(image, distances=[5], angles=[0], levels=256)`

Extracts GLCM-based texture features from images.

## 📊 Why GLCM for This Problem?

1. **Captures Spatial Relationships**: GLCM analyzes pixel intensity distributions and their relationships with neighbors
2. **Texture Analysis**: Ideal for identifying fur patterns that distinguish bears from pandas
3. **Pose Invariant**: Not affected by animal posture or orientation
4. **Robust Features**: Provides six meaningful texture descriptors for comprehensive classification

## 🚀 Usage

1. Ensure the dataset is organized in the `PandasBears/` directory with the structure shown above
2. Open `pattern recognition project.ipynb` in Jupyter Notebook
3. Run the cells sequentially to:
   - Load and preprocess the dataset
   - Extract texture features
   - Train and evaluate the classification model
   - View results and performance metrics

## 📦 Dependencies

- `numpy` - Numerical computations
- `pandas` - Data manipulation
- `PIL` (Pillow) - Image processing
- `scikit-image` - Image feature extraction (GLCM)
- `scikit-learn` - Machine learning algorithms and preprocessing
- `matplotlib` or `seaborn` - Data visualization (if used in notebook)

## 🎓 Key Concepts

### Gray-Level Co-occurrence Matrix (GLCM)

A statistical method that measures the spatial relationship between pixels. It captures texture patterns by analyzing how often pairs of pixel values occur next to each other at specific distances and angles.

### Texture-Based Features

Instead of using raw pixel values or shape descriptors, this project leverages texture patterns as they are:

- More distinctive between the two species
- Invariant to pose and perspective changes
- Rich in discriminative information for classification

## 📝 Notes

- The notebook includes detailed documentation and explanations for each step
- Image preprocessing includes empty file detection and error handling
- Labels are encoded consistently across train/test splits
- All images are resized to a fixed 150×150 pixel format for uniformity

## 👨‍💻 Author

MESK Pattern Recognition Project

---

For questions or improvements, please refer to the comprehensive comments and markdown sections in the Jupyter notebook.
