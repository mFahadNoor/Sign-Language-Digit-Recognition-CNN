
import os
import cv2
import numpy as np
import argparse
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l1, l2


def load_data(data_dir):
    X = []
    Y = []
    for i in range(10):
        class_dir = os.path.join(data_dir, str(i))
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            img = cv2.imread(img_path)
            img = cv2.resize(img, (64, 64))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            X.append(img)
            Y.append(i)
    return np.array(X), np.array(Y)

def preprocess_data(X, Y, normalize=True):
    if normalize:
        X = X / 255.0 if X.max() > 1 else X  # only divide if not already normalized
    X = X.reshape(-1, 64, 64, 1)
    # If Y is not one-hot yet, convert it
    if Y.ndim == 1:  
        Y = to_categorical(Y, num_classes=10)
    return X, Y

def build_model(dropout_ratio=0.5, l1_lambda=0.0, l2_lambda=0.0):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 1)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu', kernel_regularizer=l1(l1_lambda) if l1_lambda > 0 else l2(l2_lambda) if l2_lambda > 0 else None),
        Dropout(dropout_ratio),
        Dense(10, activation='softmax')
    ])
    return model

def main(args):
    X = np.load("dataset/X.npy")
    Y = np.load("dataset/Y.npy")
    X, Y = preprocess_data(X, Y, normalize=args.normalize)

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    model = build_model(args.dropout_ratio, args.l1_lambda, args.l2_lambda)

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    early_stopping = EarlyStopping(monitor='val_loss', patience=args.patience, restore_best_weights=True)

    history = model.fit(X_train, Y_train,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        validation_split=0.2,
                        callbacks=[early_stopping])

    loss, accuracy = model.evaluate(X_test, Y_test)
    print(f'Test Accuracy: {accuracy:.4f}')

    Y_pred = model.predict(X_test)
    Y_pred_classes = np.argmax(Y_pred, axis=1)
    Y_test_classes = np.argmax(Y_test, axis=1)

    # Plot Confusion Matrix as Heatmap
    cm = confusion_matrix(Y_test_classes, Y_pred_classes)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()

    classes = [str(i) for i in range(10)]
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)

    # Label cells with counts
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    print("\nConfusion matrix plot saved to confusion_matrix.png")

#    print('\nConfusion Matrix:')
#    print(confusion_matrix(Y_test_classes, Y_pred_classes))

    print('\nClassification Report:')
    print(classification_report(Y_test_classes, Y_pred_classes))

    # AUC-ROC Score
    Y_pred_proba = Y_pred
    auc_roc = roc_auc_score(Y_test, Y_pred_proba, multi_class='ovr')
    print(f'\nAUC-ROC Score: {auc_roc:.4f}')

    # Plot ROC Curve
    fpr = {}
    tpr = {}
    for i in range(10):
        fpr[i], tpr[i], _ = roc_curve(Y_test[:, i], Y_pred_proba[:, i])

    plt.figure(figsize=(10, 8))
    for i in range(10):
        # Interpolate to smooth
        fpr_new = np.linspace(0, 1, 500)
        tpr_smooth = np.interp(fpr_new, fpr[i], tpr[i])
        plt.plot(fpr_new, tpr_smooth, label=f'Class {i} vs Rest')

    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='best')
    plt.savefig('roc_curve.png', dpi=300)
    print('\nROC curve saved to roc_curve.png')
    
    # Plot Training vs Validation Loss
    plt.figure(figsize=(8, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training vs Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig('loss_comparison.png', dpi=300)
    print("\nLoss comparison plot saved to loss_comparison.png")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a CNN for sign language digit recognition.')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=0.00075)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--dropout_ratio', type=float, default=0.5)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--l1_lambda', type=float, default=0.0)
    parser.add_argument('--l2_lambda', type=float, default=0.00075)
    parser.add_argument('--normalize', type=bool, default=True)
    args = parser.parse_args()
    main(args)
