# Final Project of Deep Learning 

## Project Overview

This repository contains five practical mini-projects developed as part of the **Deep Learning Practical Examination – Set C**, conducted by **Red & White Skill Education**.

The project demonstrates the practical implementation of fundamental Deep Learning and Computer Vision techniques using Python and popular machine learning frameworks.

Each practical focuses on a different area of artificial intelligence, including neural network development, image processing, handwritten digit recognition, time-series forecasting, and natural language processing using pre-trained Transformer models.

The objective is to understand the complete machine learning workflow, including data collection, preprocessing, model architecture, training, evaluation, visualization, performance comparison, and model saving.

The project also emphasizes clean code, reproducibility, model interpretation, and practical understanding of Deep Learning concepts.

## Project Objectives

- Understand and implement different Deep Learning architectures.
- Perform data preprocessing and exploratory data analysis.
- Build, train, and evaluate Artificial Neural Networks.
- Apply image processing and face detection techniques using OpenCV.
- Understand the advantages of CNNs over traditional ANN architectures.
- Implement GRU-based recurrent neural networks for time-series forecasting.
- Explore pre-trained Transformer models using Hugging Face.
- Evaluate models using appropriate performance metrics.
- Visualize training performance, predictions, and model comparisons.
- Save trained models and organize project outputs for GitHub.

---

## Practical Implementations

### 1. Artificial Neural Network (ANN) – Wine Classification

**Objective:** Predict wine cultivar categories using chemical measurements through a multi-class classification model.

**Dataset:** Wine Recognition Dataset (178 samples, 13 features, 3 classes).

**Implementation:**
- Loaded and explored the Wine Recognition Dataset.
- Performed data cleaning and statistical analysis.
- Checked missing values and class distribution.
- Applied train-test splitting with stratification.
- Standardized numerical features using StandardScaler.
- Converted target labels into one-hot encoded vectors.
- Built a Sequential ANN using Keras.
- Implemented Dense layers with ReLU and Softmax activation functions.
- Trained the model using the Adam optimizer.
- Evaluated predictions using accuracy, precision, recall, and F1-score.
- Visualized training accuracy, validation accuracy, training loss, and validation loss.
- Generated a confusion matrix and classification report.
- Saved the trained model.

**Saved Model:** `ann_wine_model.h5`

### 2. OpenCV – Image Processing and Face Detection

**Objective:** Understand fundamental Computer Vision techniques through image preprocessing, colour extraction, edge detection, and face detection.

**Dataset:** Five images using scikit-image sample images and an additional selected image.

**Implementation:**
- Loaded and displayed five images.
- Analyzed image dimensions, data types, pixel values, and brightness.
- Resized images to 256 × 256 pixels.
- Converted images from BGR to HSV colour space.
- Applied colour masking using `cv2.inRange()`.
- Used morphological operations such as erosion and dilation.
- Applied Sobel edge detection in horizontal and vertical directions.
- Implemented Haar Cascade-based face detection.
- Compared face detection results using different `minNeighbors` values.
- Created visual comparisons of original and processed images.
- Saved image processing outputs.

**Output Directory:** `outputs/`

### 3. Convolutional Neural Network (CNN) – Handwritten Digit Recognition

**Objective:** Recognize handwritten digits from 0 to 9 using a CNN and compare its performance with a traditional ANN.

**Dataset:** MNIST Handwritten Digit Dataset.

**Implementation:**
- Loaded the MNIST dataset using TensorFlow/Keras.
- Used 20,000 training samples and 4,000 testing samples.
- Normalized image pixel values between 0 and 1.
- Reshaped images into the required CNN input format.
- Applied one-hot encoding to target labels.
- Built a CNN using Conv2D, MaxPooling2D, Flatten, and Dense layers.
- Developed an ANN baseline for comparison.
- Trained both models using the Adam optimizer.
- Applied EarlyStopping to improve training efficiency.
- Compared model parameters and test accuracy.
- Generated classification reports and confusion matrices.
- Visualized incorrectly classified images.
- Extracted and visualized CNN feature maps.
- Saved the trained CNN model.

**Saved Model:** `cnn_mnist_model.h5`

### 4. Recurrent Neural Network (RNN) – Temperature Forecasting

**Objective:** Predict the next day's minimum temperature using historical temperature observations with a GRU-based recurrent neural network.

**Dataset:** Daily Minimum Temperatures in Melbourne (1981–1990).

**Implementation:**
- Loaded and analyzed the time-series dataset.
- Converted date columns into datetime format.
- Checked and handled missing or invalid temperature values.
- Visualized the complete temperature series and seasonal patterns.
- Split the dataset chronologically into training and testing sets.
- Applied MinMaxScaler to normalize temperature values.
- Created sequences using a 30-day look-back window.
- Built a GRU-based RNN architecture.
- Trained the model using the Adam optimizer and Mean Squared Error loss.
- Generated temperature predictions.
- Converted scaled predictions back into Celsius.
- Compared actual and predicted temperatures.
- Evaluated performance using RMSE and MAE.
- Compared GRU performance with a naive forecasting baseline.
- Saved the trained model.

**Saved Model:** `rnn_temperature_model.h5`

### 5. Transformers – NLP Using Hugging Face

**Objective:** Explore Natural Language Processing using pre-trained Transformer models for fill-mask prediction, question answering, and text generation.

**Models Used:**
- `distilbert-base-uncased` – Fill-Mask
- `distilbert-base-cased-distilled-squad` – Question Answering
- `distilgpt2` – Text Generation

**Implementation:**
- Installed and imported the Hugging Face Transformers library.
- Prepared five India-related text paragraphs.
- Implemented fill-mask prediction and generated the top three candidate tokens.
- Developed ten question-answering examples.
- Evaluated predicted answers using confidence scores and manual verification.
- Stored question-answering results in a Pandas DataFrame.
- Tested answerable and unanswerable questions.
- Implemented text generation using DistilGPT-2.
- Generated multiple text continuations using different prompts.
- Compared text generation results at different temperature settings.
- Visualized question-answering confidence scores.
- Explored encoder-based and decoder-based Transformer architectures.
- Studied self-attention, extractive question answering, and text generation.

**Note:** These practicals use pre-trained Transformer models without additional fine-tuning.

---

## Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| TensorFlow | Deep Learning framework |
| Keras | Neural network development |
| NumPy | Numerical computations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Dataset handling and preprocessing |
| OpenCV | Image processing and face detection |
| Scikit-image | Sample image datasets |
| Hugging Face Transformers | Pre-trained Transformer models |
| PyTorch | Transformer model execution backend |

## Project Workflow

The project follows a structured machine learning workflow:

1. **Data Collection:** Load datasets and images from built-in or publicly available sources.
2. **Data Exploration:** Understand dataset dimensions, distributions, features, and patterns.
3. **Preprocessing:** Clean, normalize, resize, encode, and transform the data.
4. **Model Development:** Design ANN, CNN, and GRU architectures and configure pre-trained Transformer pipelines.
5. **Training and Inference:** Train neural networks and perform inference with Transformer models.
6. **Evaluation:** Measure performance using appropriate metrics and compare model outputs.
7. **Visualization:** Generate charts, confusion matrices, feature maps, and prediction comparisons.
8. **Model Saving:** Save trained models and processing results.
9. **Documentation:** Record results, observations, and learning outcomes.

---

## Repository Structure

```text
deep-learning-practical-exam-set-c/
│
├── DeepLearning_Practical_Exam_SetC.ipynb
│
├── ann_wine_model.h5
├── cnn_mnist_model.h5
├── rnn_temperature_model.h5
│
├── outputs/
│   ├── original_images/
│   ├── processed_images/
│   ├── colour_masks/
│   ├── morphology/
│   ├── sobel_edges/
│   └── face_detections/
│
├── summary_report.md
├── requirements.txt
└── README.md
```

*The directory structure represents the intended organization of the project deliverables.*

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/deep-learning-practical-exam-set-c.git
```

### 2. Navigate to the Project Directory

```bash
cd deep-learning-practical-exam-set-c
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

`DeepLearning_Practical_Exam_SetC.ipynb`

Run the notebook cells sequentially to reproduce the experiments and visualizations.

**Note:** The first execution of Hugging Face pipelines downloads the required pre-trained models. An internet connection is required for the initial download.

---

## Results and Performance Analysis

The following table summarizes the evaluation metrics used across the five practical implementations.

| Practical | Model / Technique | Evaluation |
|---|---|---|
| ANN | Wine Classification | Test Accuracy, Precision, Recall, F1-score |
| OpenCV | Image Processing | Number of faces detected and visual outputs |
| CNN | MNIST Classification | Test Accuracy, Parameters, Confusion Matrix |
| RNN | GRU Temperature Forecasting | RMSE and MAE |
| Transformers | NLP Pipelines | Manual Answer Correctness and Confidence Score |

### Model Performance Comparison

| Model | Test Accuracy / Result |
|---|---|
| ANN – Wine Classification | [Add actual result] |
| CNN – MNIST Classification | [Add actual result] |
| ANN – MNIST Baseline | [Add actual result] |
| GRU – Temperature Forecasting | RMSE: [Add result] |
| Naive Baseline | RMSE: [Add result] |
| OpenCV – Face Detection | [Add detection results] |
| Transformers – Question Answering | [Add correct answers out of 10] |

*All performance values should be updated using the actual results generated by the executed notebook.*

---

## Key Learnings and Outcomes

Through these practical implementations, I developed a better understanding of how different Deep Learning architectures solve different types of problems.

- Learned how ANN architectures process structured numerical data for classification.
- Understood the importance of feature scaling, activation functions, loss functions, and model evaluation.
- Gained practical experience with OpenCV image processing, colour segmentation, morphological operations, edge detection, and Haar Cascade face detection.
- Understood how CNN layers automatically extract spatial features from images.
- Compared CNN and ANN architectures to understand parameter efficiency and image classification performance.
- Learned how GRU networks process sequential data and capture temporal dependencies.
- Understood the importance of chronological splitting and avoiding data leakage in time-series forecasting.
- Explored Transformer architectures and their applications in modern NLP.
- Gained experience with pre-trained Hugging Face models for language understanding and generation.
- Improved practical skills in Python programming, data visualization, model evaluation, and GitHub project documentation.

---

## Challenges and Observations

During the implementation, different challenges were encountered across the practicals, including selecting suitable preprocessing techniques, understanding neural network architectures, managing training performance, interpreting evaluation metrics, and analyzing model predictions.

The comparison of CNN and ANN models provided practical insight into the importance of feature extraction and parameter sharing. The GRU implementation demonstrated the importance of sequence preparation and chronological data splitting. Transformer experiments highlighted that fluent generated text does not always guarantee factual correctness.

These experiments helped connect theoretical Deep Learning concepts with practical implementation.

---

## Future Improvements

With additional time and computational resources, the project could be extended through:

- Hyperparameter tuning and experimentation with deeper neural network architectures.
- Comparing additional CNN architectures for image classification.
- Experimenting with LSTM and other sequence models for forecasting.
- Evaluating advanced face detection techniques.
- Fine-tuning Transformer models on domain-specific datasets.
- Implementing additional NLP tasks such as text classification and summarization.
- Developing interactive applications to demonstrate trained models.
- Improving model performance through systematic experimentation.

---

## Project Deliverables

- Fully executed Jupyter Notebook.
- Three saved Deep Learning models.
- OpenCV image processing outputs.
- Project summary report.
- Python dependency requirements.
- GitHub repository with complete documentation.
- Recorded practical examination demonstration.

## Video Demonstration

**Practical Examination Video:** [Add your Google Drive or YouTube Unlisted link here]

The demonstration includes the implementation, model architectures, visualizations, predictions, and evaluation results of all five practicals.

---

## Acknowledgement

This project was completed as part of the **Deep Learning Practical Examination – Set C** at **Red & White Skill Education**.

I would like to express my gratitude to my instructors for their guidance and support throughout the learning and implementation process.

This practical project provided valuable hands-on experience in Deep Learning, Computer Vision, Neural Networks, Time-Series Forecasting, and Natural Language Processing.

---

**Developed as part of the Deep Learning Practical Examination – Set C**

**Author:** Swarna Pathak
