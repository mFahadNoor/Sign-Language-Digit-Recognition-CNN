# Sign Language Digit Recognition (0-9) using CNN

This repository contains a Convolutional Neural Network (CNN) model, built in Python, for classifying images of sign language digits from 0 to 9. The model is designed to provide a robust solution for computer vision-based hand sign recognition.

The main script `sign.py` handles data loading, model building, training, and evaluation.

## 🚀 Model Performance

The model was trained and evaluated on the provided dataset, achieving approximately **84% accuracy** on the test set with an **AUC-ROC score of 0.98**.

The performance and training characteristics of the model are visualized below.

### Training vs. Validation Loss

This plot shows the model's loss on the training and validation datasets over each epoch, helping to identify overfitting.

![Training and Validation Loss](loss_comparison.png)

### ROC Curve (Receiver Operating Characteristic)

The ROC curve illustrates the model's diagnostic ability across all classes. An AUC score of 0.98 indicates excellent separability.

![ROC Curve](roc_curve.png)

### Confusion Matrix

The confusion matrix provides a detailed breakdown of the model's performance, showing correct and incorrect predictions for each of the 10 digit classes.

![Confusion Matrix](confusion_matrix.png)

## 🛠️ Technologies Used

* **Python 3.x**
* **TensorFlow / Keras** (for building and training the CNN)
* **Scikit-learn** (for metrics and ROC/AUC calculation)
* **NumPy** (for numerical operations)
* **Matplotlib / Seaborn** (for plotting)
* **OpenCV (cv2)** (for image processing)

## 🏁 How to Use

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/mFahadN/Sign-Language-Digit-Recognition-CNN.git
    cd Sign-Language-Digit-Recognition-CNN
    ```

2.  **Set up a virtual environment (Recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the dependencies:**
    The `requirements.txt` file contains all necessary Python packages.
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the training script:**
    The `sign.py` script will load the data from the `dataset/` directory, build the model, and begin the training and evaluation process.
    ```bash
    python sign.py
    ```

    You can also pass arguments to customize the training run (e.g., batch size, epochs, learning rate). See the `argparse` section in `sign.py` for all available options.
    ```bash
    python sign.py --epochs 50 --batch_size 64 --learning_rate 0.001
    ```

*Dataset Used: 'ardamavi\'s sign language digits dataset'*
