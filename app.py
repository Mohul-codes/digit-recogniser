import tkinter as tk
from PIL import ImageGrab, Image, ImageOps
import numpy as np
from tensorflow.keras.models import load_model

class App(tk.Tk):
    def __init__(self):  
        super().__init__()
        self.title("Handwritten Digit Recognizer")
        self.geometry("400x450")

        self.model = load_model('mnist_digit_recognizer.keras')

        self.last_x, self.last_y = None, None
        self.pen_width = 25 

        self.create_widgets()
        self.setup_bindings()

    def create_widgets(self):
        self.canvas = tk.Canvas(self, width=300, height=300, bg="white", cursor="cross")
        self.canvas.pack(pady=20)

        control_frame = tk.Frame(self)
        control_frame.pack(pady=10)

        self.predict_btn = tk.Button(control_frame, text="Recognize Digit", command=self.predict_digit)
        self.predict_btn.pack(side=tk.LEFT, padx=10)

        self.clear_btn = tk.Button(control_frame, text="Clear Canvas", command=self.clear_canvas)
        self.clear_btn.pack(side=tk.LEFT, padx=10)

        self.result_label = tk.Label(self, text="Draw a digit and click Recognize", font=("Helvetica", 16))
        self.result_label.pack(pady=20)

    def setup_bindings(self):
        self.canvas.bind("<Button-1>", self.start_drawing)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.reset_drawing)

    def start_drawing(self, event):
        self.last_x, self.last_y = event.x, event.y

    def draw(self, event):
        if self.last_x and self.last_y:
            self.canvas.create_line(self.last_x, self.last_y, event.x, event.y,
                                    width=self.pen_width, fill="black",
                                    capstyle=tk.ROUND, smooth=tk.TRUE)
        self.last_x, self.last_y = event.x, event.y

    def reset_drawing(self, event):
        self.last_x, self.last_y = None, None

    def clear_canvas(self):
        self.canvas.delete("all")
        self.result_label.config(text="Draw a digit and click Recognize")

    def process_and_predict(self, img):
        
        img = img.convert('L')
        img = ImageOps.invert(img)
        img = img.resize((28, 28), Image.Resampling.LANCZOS)
        img_array = np.array(img) / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)

        prediction = self.model.predict(img_array)
        digit = np.argmax(prediction)
        confidence = np.max(prediction)
        return digit, confidence

    def predict_digit(self):
        x = self.canvas.winfo_rootx()
        y = self.canvas.winfo_rooty()
        x1 = x + self.canvas.winfo_width()
        y1 = y + self.canvas.winfo_height()
        
        img = ImageGrab.grab(bbox=(x, y, x1, y1))
        digit, confidence = self.process_and_predict(img)
        self.result_label.config(text=f"Predicted: {digit} ({confidence*100:.2f}% confidence)")

if __name__ == "__main__":
    app = App()
    app.mainloop()