import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import os

class LabelMasterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("LabelMaster - Anomaly Detection Labeling Tool")
        self.root.geometry("1000x700")

        # State variables
        self.video_path = None
        self.cap = None
        self.image_files = []
        self.mode = None # 'video' or 'images'
        self.total_frames = 0
        self.current_frame_index = 0
        self.labels = None  # Will be a numpy array
        self.is_playing = False
        self.photo = None # Keep reference to avoid garbage collection
        
        # Range selection state
        self.range_start = None
        self.range_end = None

        # UI Components
        self._setup_ui()

    def _setup_ui(self):
        # Top Menu
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Upload Video (MP4)", command=self.open_video)
        file_menu.add_command(label="Open Image Folder", command=self.open_image_folder)
        file_menu.add_command(label="Save Labels (.npy)", command=self.save_labels)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        menubar.add_cascade(label="File", menu=file_menu)
        self.root.config(menu=menubar)

        # Main Content Area
        self.main_frame = tk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Video Display
        self.canvas_frame = tk.Frame(self.main_frame, bg="black")
        self.canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.canvas = tk.Canvas(self.canvas_frame, bg="black")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Controls Area
        self.controls_frame = tk.Frame(self.root)
        self.controls_frame.pack(fill=tk.X, padx=10, pady=10)

        # Slider
        self.slider_var = tk.IntVar()
        self.slider = tk.Scale(self.controls_frame, from_=0, to=0, orient=tk.HORIZONTAL, 
                               variable=self.slider_var, command=self.on_slider_move)
        self.slider.pack(fill=tk.X, pady=(5, 0))

        # Timeline Visualization
        self.timeline_canvas = tk.Canvas(self.controls_frame, height=20, bg="#e0e0e0", highlightthickness=0)
        self.timeline_canvas.pack(fill=tk.X, pady=(0, 5))
        self.timeline_canvas.bind("<Button-1>", self.on_timeline_click)

        # Range Selection Controls
        self.range_frame = tk.LabelFrame(self.controls_frame, text="Batch Selection (Range)", padx=5, pady=5)
        self.range_frame.pack(fill=tk.X, pady=5)
        
        self.btn_set_start = tk.Button(self.range_frame, text="Set Start [", command=self.set_range_start)
        self.btn_set_start.pack(side=tk.LEFT, padx=5)
        
        self.btn_set_end = tk.Button(self.range_frame, text="Set End ]", command=self.set_range_end)
        self.btn_set_end.pack(side=tk.LEFT, padx=5)
        
        self.range_info_var = tk.StringVar(value="Range: None")
        tk.Label(self.range_frame, textvariable=self.range_info_var, width=20).pack(side=tk.LEFT, padx=5)
        
        self.btn_mark_range_abnormal = tk.Button(self.range_frame, text="Mark Range Abnormal", bg="#ffcccc", command=lambda: self.mark_range(1))
        self.btn_mark_range_abnormal.pack(side=tk.LEFT, padx=5)
        
        self.btn_mark_range_normal = tk.Button(self.range_frame, text="Mark Range Normal", bg="#ccffcc", command=lambda: self.mark_range(0))
        self.btn_mark_range_normal.pack(side=tk.LEFT, padx=5)

        # Buttons Frame
        self.buttons_frame = tk.Frame(self.controls_frame)
        self.buttons_frame.pack(fill=tk.X, pady=5)

        # Navigation Buttons
        tk.Button(self.buttons_frame, text="<< Prev", command=self.prev_frame).pack(side=tk.LEFT, padx=5)
        self.play_btn = tk.Button(self.buttons_frame, text="Play", command=self.toggle_play)
        self.play_btn.pack(side=tk.LEFT, padx=5)
        tk.Button(self.buttons_frame, text="Next >>", command=self.next_frame).pack(side=tk.LEFT, padx=5)

        # Labeling Controls
        self.label_status_var = tk.StringVar(value="Normal")
        self.label_btn = tk.Button(self.buttons_frame, text="Mark as Abnormal", bg="lightgray", command=self.toggle_label)
        self.label_btn.pack(side=tk.RIGHT, padx=20)
        
        self.status_label = tk.Label(self.buttons_frame, textvariable=self.label_status_var, font=("Arial", 12, "bold"), fg="green")
        self.status_label.pack(side=tk.RIGHT, padx=5)

        # Info Bar
        self.info_var = tk.StringVar(value="No video loaded.")
        tk.Label(self.root, textvariable=self.info_var, bd=1, relief=tk.SUNKEN, anchor=tk.W).pack(side=tk.BOTTOM, fill=tk.X)

        # Key bindings
        self.root.bind("<Left>", lambda e: self.prev_frame())
        self.root.bind("<Right>", lambda e: self.next_frame())
        self.root.bind("<space>", lambda e: self.toggle_label())

    def open_video(self):
        file_path = filedialog.askopenfilename(filetypes=[("MP4 Video", "*.mp4")])
        if not file_path:
            return

        self.video_path = file_path
        self.mode = 'video'
        self.cap = cv2.VideoCapture(self.video_path)
        
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open video file.")
            return

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._reset_state()

    def open_image_folder(self):
        folder_path = filedialog.askdirectory()
        if not folder_path:
            return

        # Get all image files
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        self.image_files = sorted([
            os.path.join(folder_path, f) for f in os.listdir(folder_path) 
            if f.lower().endswith(valid_extensions)
        ])

        if not self.image_files:
            messagebox.showerror("Error", "No image files found in the selected folder.")
            return

        self.video_path = folder_path # Use folder path as reference
        self.mode = 'images'
        self.total_frames = len(self.image_files)
        self._reset_state()

    def _reset_state(self):
        self.current_frame_index = 0
        self.range_start = None
        self.range_end = None
        self.range_info_var.set("Range: None")
        
        # Try to load existing labels
        expected_npy_path = os.path.splitext(self.video_path)[0] + ".npy"
        if os.path.exists(expected_npy_path):
            try:
                loaded_labels = np.load(expected_npy_path)
                if len(loaded_labels) == self.total_frames:
                    self.labels = loaded_labels
                    messagebox.showinfo("Info", f"Loaded existing labels from {expected_npy_path}")
                else:
                    messagebox.showwarning("Warning", f"Found {expected_npy_path} but length mismatch. Initializing new labels.")
                    self.labels = np.zeros(self.total_frames, dtype=int)
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load {expected_npy_path}: {e}")
                self.labels = np.zeros(self.total_frames, dtype=int)
        else:
            # Initialize labels (0: Normal, 1: Abnormal)
            self.labels = np.zeros(self.total_frames, dtype=int)
        
        # Update UI
        self.slider.config(to=self.total_frames - 1)
        self.slider_var.set(0)
        self.update_frame()
        self.update_info()
        self.draw_timeline()

    def draw_timeline(self):
        if self.labels is None:
            return
        
        self.timeline_canvas.delete("all")
        w = self.timeline_canvas.winfo_width()
        h = self.timeline_canvas.winfo_height()
        
        if w <= 1: # Canvas not ready yet
            self.root.after(100, self.draw_timeline)
            return

        # Draw abnormal regions
        # Optimization: Don't draw a line for every frame if total_frames > w
        # Instead, iterate through pixels or chunks
        
        # Simple approach: Find runs of 1s
        is_abnormal = False
        start_idx = 0
        
        # Scale factor
        scale = w / self.total_frames if self.total_frames > 0 else 0
        
        for i in range(self.total_frames):
            val = self.labels[i]
            if val == 1 and not is_abnormal:
                is_abnormal = True
                start_idx = i
            elif val == 0 and is_abnormal:
                is_abnormal = False
                # Draw rectangle
                x1 = start_idx * scale
                x2 = i * scale
                self.timeline_canvas.create_rectangle(x1, 0, x2, h, fill="red", outline="red")
        
        # If ended on abnormal
        if is_abnormal:
            x1 = start_idx * scale
            x2 = self.total_frames * scale
            self.timeline_canvas.create_rectangle(x1, 0, x2, h, fill="red", outline="red")

        # Draw current position indicator
        cur_x = self.current_frame_index * scale
        self.timeline_canvas.create_line(cur_x, 0, cur_x, h, fill="blue", width=2)

        # Draw selection range if active
        if self.range_start is not None:
            x_start = self.range_start * scale
            self.timeline_canvas.create_line(x_start, 0, x_start, h, fill="orange", width=2, dash=(2, 2))
            
            if self.range_end is not None:
                x_end = self.range_end * scale
                self.timeline_canvas.create_line(x_end, 0, x_end, h, fill="orange", width=2, dash=(2, 2))
                # Highlight area
                start = min(self.range_start, self.range_end)
                end = max(self.range_start, self.range_end)
                self.timeline_canvas.create_rectangle(start*scale, 0, end*scale, h, fill="orange", stipple="gray25", outline="")

    def on_timeline_click(self, event):
        if self.total_frames == 0:
            return
        w = self.timeline_canvas.winfo_width()
        click_x = event.x
        frame_idx = int((click_x / w) * self.total_frames)
        frame_idx = max(0, min(frame_idx, self.total_frames - 1))
        
        self.current_frame_index = frame_idx
        self.slider_var.set(frame_idx)
        self.update_frame()

    def set_range_start(self):
        self.range_start = self.current_frame_index
        self.update_range_info()
        self.draw_timeline()

    def set_range_end(self):
        self.range_end = self.current_frame_index
        self.update_range_info()
        self.draw_timeline()

    def update_range_info(self):
        s = self.range_start if self.range_start is not None else "?"
        e = self.range_end if self.range_end is not None else "?"
        self.range_info_var.set(f"Range: {s} - {e}")

    def mark_range(self, value):
        if self.range_start is None or self.range_end is None:
            messagebox.showwarning("Warning", "Please set both Start and End frames first.")
            return
        
        start = min(self.range_start, self.range_end)
        end = max(self.range_start, self.range_end)
        
        self.labels[start : end + 1] = value
        self.update_label_display()
        self.draw_timeline()
        messagebox.showinfo("Info", f"Marked frames {start} to {end} as {'Abnormal' if value==1 else 'Normal'}.")

    def update_frame(self):
        if self.mode == 'video':
            if self.cap is None:
                return
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame_index)
            ret, frame = self.cap.read()
            if not ret:
                return
        elif self.mode == 'images':
            if not self.image_files:
                return
            frame_path = self.image_files[self.current_frame_index]
            frame = cv2.imread(frame_path)
            if frame is None:
                return
        else:
            return

        # Convert color from BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize to fit canvas (simple aspect ratio preservation)
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width > 1 and canvas_height > 1:
            img_h, img_w, _ = frame.shape
            scale = min(canvas_width/img_w, canvas_height/img_h)
            new_w = int(img_w * scale)
            new_h = int(img_h * scale)
            frame = cv2.resize(frame, (new_w, new_h))

        image = Image.fromarray(frame)
        self.photo = ImageTk.PhotoImage(image)
        
        self.canvas.delete("all")
        # Center the image
        x_center = canvas_width // 2
        y_center = canvas_height // 2
        self.canvas.create_image(x_center, y_center, image=self.photo, anchor=tk.CENTER)
        
        self.update_label_display()
        self.update_info()
        self.draw_timeline() # Update timeline cursor

    def update_label_display(self):
        if self.labels is None:
            return
            
        is_abnormal = self.labels[self.current_frame_index] == 1
        if is_abnormal:
            self.label_status_var.set("ABNORMAL")
            self.status_label.config(fg="red")
            self.label_btn.config(text="Mark as Normal", bg="#ffcccc")
        else:
            self.label_status_var.set("Normal")
            self.status_label.config(fg="green")
            self.label_btn.config(text="Mark as Abnormal", bg="lightgray")

    def toggle_label(self):
        if self.labels is None:
            return
        
        # Toggle 0 -> 1 or 1 -> 0
        self.labels[self.current_frame_index] = 1 - self.labels[self.current_frame_index]
        self.update_label_display()
        self.draw_timeline()

    def prev_frame(self):
        if self.current_frame_index > 0:
            self.current_frame_index -= 1
            self.slider_var.set(self.current_frame_index)
            self.update_frame()

    def next_frame(self):
        if self.total_frames > 0 and self.current_frame_index < self.total_frames - 1:
            self.current_frame_index += 1
            self.slider_var.set(self.current_frame_index)
            self.update_frame()

    def on_slider_move(self, val):
        self.current_frame_index = int(val)
        self.update_frame()

    def toggle_play(self):
        if self.is_playing:
            self.is_playing = False
            self.play_btn.config(text="Play")
        else:
            self.is_playing = True
            self.play_btn.config(text="Pause")
            self.play_loop()

    def play_loop(self):
        if self.is_playing and self.current_frame_index < self.total_frames - 1:
            self.current_frame_index += 1
            self.slider_var.set(self.current_frame_index)
            self.update_frame()
            # Play at approx 30 fps (33ms)
            self.root.after(33, self.play_loop)
        else:
            self.is_playing = False
            self.play_btn.config(text="Play")

    def update_info(self):
        if self.total_frames > 0:
            self.info_var.set(f"Frame: {self.current_frame_index + 1} / {self.total_frames} | File: {os.path.basename(self.video_path)}")

    def save_labels(self):
        if self.labels is None:
            messagebox.showwarning("Warning", "No labels to save.")
            return
            
        file_path = filedialog.asksaveasfilename(defaultextension=".npy", filetypes=[("NumPy Array", "*.npy")])
        if file_path:
            np.save(file_path, self.labels)
            messagebox.showinfo("Success", f"Labels saved to {file_path}")

if __name__ == "__main__":
    root = tk.Tk()
    app = LabelMasterApp(root)
    root.mainloop()
