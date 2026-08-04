# ✍️ MNIST Digit Recognizer

> A small desktop MNIST digit recognizer: a **Tkinter GUI** you draw digits into and **TensorFlow/Keras** models that predict the digit. Includes two GUI front-ends and training scripts so students or developers can train models and run a local recognizer.

---

## What Is This?

Draw a digit on the canvas, and the app instantly predicts what number you drew — powered by a convolutional neural network trained on the classic [MNIST dataset](http://yann.lecun.com/exdb/mnist/). The project ships with two variants: a **simple** version for quick experimentation and an **advanced** version with data augmentation and learning-rate scheduling for better accuracy.

---

## 🛠️ Stack

| Component | Technology |
|---|---|
| **Language** | Python (100%) |
| **ML Framework** | [TensorFlow](https://www.tensorflow.org/) / [Keras](https://keras.io/) |
| **Desktop GUI** | [Tkinter](https://docs.python.org/3/library/tkinter.html) |
| **Image Processing** | [Pillow](https://pillow.readthedocs.io/) (PIL / ImageGrab / ImageOps) |
| **Numerical** | [NumPy](https://numpy.org/) |

---

## 📁 Project Structure

```
digit-recogniser/
├── app.py                        # Tkinter GUI (loads mnist_digit_recognizer.keras)
├── app2.py                       # Enhanced Tkinter GUI (loads advanced_mnist_recognizer.keras)
├── data.py                       # Simple MNIST training script → saves mnist_digit_recognizer.keras
├── data2.py                      # Advanced training script with augmentation/LR schedule
│                                 #   → saves advanced_mnist_recognizer.keras
├── ml paper final.docx           # Project report (Word)
├── ml paper finals.pdf           # Project report (PDF)
└── .gitignore
```

---

## ⚙️ How It Fits Together

```
┌─────────────────────────────────────────────────────┐
│                   Training Phase                     │
│                                                      │
│   data.py ──────▶ mnist_digit_recognizer.keras       │
│   data2.py ─────▶ advanced_mnist_recognizer.keras    │
│                                                      │
│   (Download MNIST → Build CNN → Train → Save model)  │
└─────────────────────────────────────────────────────┘
                          │
                    saved .keras files
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│                  Inference Phase                     │
│                                                      │
│   app.py / app2.py                                   │
│                                                      │
│   ┌──────────┐    ImageGrab    ┌──────────────────┐  │
│   │ Tkinter  │ ──────────────▶ │ Preprocess to    │  │
│   │ Canvas   │    capture      │ 28×28 grayscale  │  │
│   │ (draw)   │                 └────────┬─────────┘  │
│   └──────────┘                          │            │
│                                         ▼            │
│                                ┌────────────────┐    │
│                                │ Keras model    │    │
│                                │ .predict()     │    │
│                                └────────┬───────┘    │
│                                         │            │
│                                         ▼            │
│                              ┌──────────────────┐    │
│                              │ Display digit +  │    │
│                              │ confidence %     │    │
│                              └──────────────────┘    │
└─────────────────────────────────────────────────────┘
```

1. **`data.py` / `data2.py`** prepare MNIST, define and train convolutional models, and save Keras model files (`mnist_digit_recognizer.keras` or `advanced_mnist_recognizer.keras`).
2. **`app.py`** and **`app2.py`** provide a drawing canvas, capture the canvas region (via `PIL.ImageGrab`), preprocess to 28×28 grayscale, then load the saved Keras model and run `predict()` to show the digit + confidence.
3. **`app2.py`** includes a stronger model expectation and nicer UX / validation.

---

## 🚀 How to Run

> **Prerequisites:** Python 3.8+ (match your TensorFlow build), pip, and a GUI environment (Windows / macOS / Linux with X server).

### 1. Install Dependencies

```bash
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
# source venv/bin/activate

pip install --upgrade pip
pip install tensorflow pillow numpy
```

### 2. Train the Model

> ⚡ Required if the `.keras` model file is not already present.

```bash
# Train simple model (quick)
python data.py

# Or train advanced model (recommended for better accuracy)
python data2.py
```

### 3. Run the GUI

```bash
# Run the GUI that expects the simple model
python app.py

# Or run the enhanced GUI (preferred if you ran data2.py)
python app2.py
```

---

## 📝 Notes

- **`app.py`** expects `mnist_digit_recognizer.keras`; **`app2.py`** expects `advanced_mnist_recognizer.keras`. If those `.keras` files are not present, `app2.py` exits with an error message instructing you to run the training script.
- **`ImageGrab`** behaves differently on headless Linux; on Linux you may need an X server or use alternative capture methods. On Windows / macOS it works out of the box.
- For **GPU acceleration**, install the appropriate `tensorflow` package for your GPU and drivers; otherwise the CPU build will work but training will be slower.

---

## 📜 License

This project is for educational / demonstration purposes.
