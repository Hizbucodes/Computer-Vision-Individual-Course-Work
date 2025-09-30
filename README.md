# Plant Disease Detection Using CNN and MobileNetV2

This project implements a deep learning-based system for automatic **plant disease detection** using the **PlantVillage dataset**. The project includes a custom CNN baseline and a **MobileNetV2 transfer learning** model for improved classification accuracy.  

---

## Features

- Preprocessing and organizing PlantVillage dataset.  
- Baseline **CNN** model for comparison.  
- **MobileNetV2 Transfer Learning** with head training and fine-tuning.  
- Model evaluation with **accuracy, precision, recall, F1-score**, and **confusion matrix**.  
- Models saved in multiple formats: `Keras`, `HDF5`, and TensorFlow `SavedModel`.  

---

## Requirements

- Python 3.8+  
- TensorFlow 2.x  
- Keras  
- NumPy, Pandas, Matplotlib  
- scikit-learn  

Install dependencies via:

```bash
pip install tensorflow keras numpy pandas matplotlib scikit-learn
```

## Dataset
The project uses the PlantVillage dataset, which contains images of healthy and diseased plant leaves. Organize the dataset as:

PlantVillage/
    Train/
        Class1/
        Class2/
        ...
    Validation/
        Class1/
        Class2/
        ...
    Test/
        Class1/
        Class2/
        ...


## How to Run

Data Preprocessing
```bash
python data_preprocessing.py
```

Train Baseline CNN
```bash
python train_custom_cnn.py
```

Train MobileNetV2 Transfer Learning Model

Stage 1 – Head Training:
```bash
python train_mobilenet_head.py
```

Stage 2 – Fine-Tuning:
```bash
python train_mobilenet_finetune.py
```

Evaluate Model
```bash
python evaluate_model.py --model_path mobilenet_final.keras
```
after running the model evaluation it generates confusion matrix and classification report.

Predict on New Images
```bash
python predict_image.py --image_path path/to/image.jpg --model_path mobilenet_final.keras
```
This will Outputs predicted class and confidence score.


## Project Artifacts
mobilenet_final.keras — final trained MobileNetV2 model.

mobilenet_finetuned.h5 — fine-tuned checkpoint.

mobilenet_head.h5 — head training checkpoint.

mobilenet_confusion_matrix.csv — confusion matrix.

mobilenet_eval_report.csv — classification report.

custom_cnn_final.h5 — baseline CNN.
