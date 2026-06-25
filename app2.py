import tkinter as tk
from PIL import ImageGrab, Image, ImageOps
import numpy as np
from tensorflow.keras.models import load_model

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Handwritten Digit Recognizer")
        self.geometry("400x500")

        # --- MODIFICATION ---
        # Load the model saved by your advanced 'data.py' script
        try:
            self.model = load_model('advanced_mnist_recognizer.keras')
            print("Model 'advanced_mnist_recognizer.keras' loaded successfully.")
        except IOError:
            print("Error: 'advanced_mnist_recognizer.keras' not found.")
            print("Please run the 'data.py' script first to train and save the model.")
            self.destroy()
            return
        # --------------------

        self.last_x, self.last_y = None, None
        self.pen_width = 25  # Increased thickness helps match MNIST training data

        self.create_widgets()
        self.setup_bindings()

    def create_widgets(self):
        # Configure the canvas
        self.canvas = tk.Canvas(self, width=300, height=300, bg="white", cursor="cross", relief="ridge", bd=2)
        self.canvas.pack(pady=20)

        # Frame for control buttons
        control_frame = tk.Frame(self)
        control_frame.pack(pady=10)

        self.predict_btn = tk.Button(control_frame, text="Recognize Digit", command=self.predict_digit, font=("Helvetica", 12))
        self.predict_btn.pack(side=tk.LEFT, padx=10, ipady=5)

        self.clear_btn = tk.Button(control_frame, text="Clear Canvas", command=self.clear_canvas, font=("Helvetica", 12))
        self.clear_btn.pack(side=tk.LEFT, padx=10, ipady=5)

        # Label to show the prediction result
        self.result_label = tk.Label(self, text="Draw a digit and click Recognize", font=("Helvetica", 16))
        self.result_label.pack(pady=20)

    def setup_bindings(self):
        # Bind mouse events to canvas functions
        self.canvas.bind("<Button-1>", self.start_drawing)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.reset_drawing)

    def start_drawing(self, event):
        # Record starting position
        self.last_x, self.last_y = event.x, event.y

    def draw(self, event):
        # Draw a line from the last position to the current one
        if self.last_x and self.last_y:
            self.canvas.create_line(self.last_x, self.last_y, event.x, event.y,
                                    width=self.pen_width, fill="black",
                                    capstyle=tk.ROUND, smooth=tk.TRUE)
        self.last_x, self.last_y = event.x, event.y

    def reset_drawing(self, event):
        # Reset last position when mouse button is released
        self.last_x, self.last_y = None, None

    def clear_canvas(self):
        # Clear all drawings from the canvas
        self.canvas.delete("all")
        self.result_label.config(text="Draw a digit and click Recognize")

    def process_and_predict(self, img):
        """
        Process the raw canvas image to match the format of the MNIST dataset.
        """
        # 1. Convert to grayscale ('L' mode)
        img = img.convert('L')
        
        # 2. Invert colors (MNIST has white digits on black background)
        img = ImageOps.invert(img)
        
        # 3. Resize to 28x28 using high-quality downsampling
        img = img.resize((28, 28), Image.Resampling.LANCZOS)
        
        # 4. Convert to numpy array and normalize pixel values (0-1)
        img_array = np.array(img) / 255.0
        
        # 5. Reshape to match the model's input shape (1, 28, 28, 1)
        img_array = img_array.reshape(1, 28, 28, 1)

        # 6. Make prediction
        prediction = self.model.predict(img_array)
        digit = np.argmax(prediction)       # Get the index (digit) with the highest probability
        confidence = np.max(prediction) # Get the probability value
        
        return digit, confidence

    def predict_digit(self):
        # Get the coordinates of the canvas widget
        x = self.canvas.winfo_rootx()
        y = self.canvas.winfo_rooty()
        x1 = x + self.canvas.winfo_width()
        y1 = y + self.canvas.winfo_height()
        
        # Grab a screenshot of the canvas area
        img = ImageGrab.grab(bbox=(x, y, x1, y1))
        
        # Process the image and get the prediction
        digit, confidence = self.process_and_predict(img)
        
        # Update the result label
        self.result_label.config(text=f"Predicted: {digit} ({confidence*100:.2f}% confidence)")

if __name__ == "__main__":
    app = App()
    app.mainloop()
