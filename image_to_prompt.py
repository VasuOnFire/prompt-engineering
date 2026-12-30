import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
import ollama

MODEL = "qwen3-vl:8b"
image_path = None

def upload_image():
    global image_path
    file = filedialog.askopenfilename(
        title="Choose an image",
        filetypes=[("Images", "*.png *.jpg *.jpeg *.webp")]
    )
    if file:
        image_path = file
        image_label.config(text=Path(file).name)
        result_box.delete("1.0", tk.END)

def generate_prompt():
    if not image_path:
        messagebox.showwarning("No Image", "Please upload an image first.")
        return

    result_box.delete("1.0", tk.END)
    result_box.insert(tk.END, "Analyzing image... Please wait.")
    root.update_idletasks()

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[{
                "role": "user",
                "content": """
Analyze this image and create a detailed AI image-generation prompt.
Describe the subject, objects, colors, background, composition,
camera angle, lighting, mood, and visual style.
Do not invent details that cannot be seen.
Return the image description, detailed generation prompt,
and a negative prompt for unwanted visual defects.
""",
                "images": [image_path]
            }],
            options={"temperature": 0.3}
        )

        result = response["message"]["content"]
        result_box.delete("1.0", tk.END)
        result_box.insert(tk.END, result)

    except Exception as error:
        messagebox.showerror("Error", str(error))

def save_prompt():
    content = result_box.get("1.0", tk.END).strip()
    if not content:
        messagebox.showwarning("No Prompt", "Generate a prompt first.")
        return

    file = filedialog.asksaveasfilename(
        title="Save generated prompt",
        defaultextension=".txt",
        filetypes=[("Text files", "*.txt")]
    )
    if file:
        Path(file).write_text(content, encoding="utf-8")
        messagebox.showinfo("Saved", "Prompt saved successfully!")

root = tk.Tk()
root.title("Ollama AI Image-to-Prompt Generator")
root.geometry("700x600")

tk.Label(root, text="AI Image-to-Prompt Generator",
         font=("Arial", 18, "bold")).pack(pady=15)

tk.Button(root, text="📁 Upload Image",
          command=upload_image).pack(pady=5)

image_label = tk.Label(root, text="No image selected")
image_label.pack(pady=5)

tk.Button(root, text="✨ Generate Prompt",
          command=generate_prompt).pack(pady=10)

result_box = tk.Text(root, wrap="word", font=("Arial", 11))
result_box.pack(fill="both", expand=True, padx=15, pady=10)

tk.Button(root, text="💾 Save Prompt",
          command=save_prompt).pack(pady=10)

root.mainloop()
