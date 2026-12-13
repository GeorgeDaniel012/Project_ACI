import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import time
import cv2
import numpy as np

from PIL import Image, ImageTk, ImageDraw

from segmenter import YoloSegmenter, pick_at
from selective import (
    blur_background,
    gaussian_blur_segments,
    motion_blur_segments,
    deblur_segments,
    get_adapter
)

class SegmentApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Region of Interest Blur and Deblur")
        self.root.geometry("1200x800")

        self.image = None
        self.result = None
        self.segments = []
        self.targets = []
        self.segmenter = None

        self.photos = {}
        self.scales = {}

        self.setup_ui()

    def setup_ui(self):
        controls = ttk.Frame(self.root, padding=5)
        controls.pack(fill=tk.X)

        # first row (actions, selections)
        ttk.Button(
            controls,
            text="Upload image",
            command=self.upload_file
        ).pack(side=tk.LEFT, padx=5)

        ttk.Button(
            controls,
            text="Segment image",
            command=self.segment_image
        ).pack(side=tk.LEFT, padx=5)

        ttk.Label(controls, text="Action:").pack(side=tk.LEFT, padx=5)

        self.action_var = tk.StringVar(value="deblur")

        ttk.Combobox(
            controls,
            textvariable=self.action_var,
            values=["deblur", "gaussian-blur", "motion-blur", "bg-blur"],
            state="readonly",
            width=12
        ).pack(side=tk.LEFT)

        ttk.Label(controls, text="Model:").pack(side=tk.LEFT, padx=5)

        self.model_var = tk.StringVar(value="nafnet")

        ttk.Combobox(
            controls,
            textvariable=self.model_var,
            values=["dgan", "nafnet", "restormer"],
            state="readonly",
            width=12
        ).pack(side=tk.LEFT)

        self.multi_var = tk.BooleanVar(value=False)

        ttk.Checkbutton(
            controls,
            text="Multi-select",
            variable=self.multi_var
        ).pack(side=tk.LEFT, padx=10)

        ttk.Button(
            controls,
            text="Process",
            command=self.process_image
        ).pack(side=tk.LEFT, padx=5)

        ttk.Button(
            controls,
            text="Save result",
            command=self.save_result
        ).pack(side=tk.LEFT, padx=5)

        params = ttk.Frame(self.root, padding=5)
        params.pack(fill=tk.X)

        # second row (parameters)
        ttk.Label(params, text="Padding:").pack(side=tk.LEFT)
        self.padding_var = tk.IntVar(value=16)
        ttk.Spinbox(
            params, from_=0, to=200,
            textvariable=self.padding_var, width=6
        ).pack(side=tk.LEFT, padx=5)

        ttk.Label(params, text="Feather:").pack(side=tk.LEFT)
        self.feather_var = tk.IntVar(value=0)
        ttk.Spinbox(
            params, from_=0, to=100,
            textvariable=self.feather_var, width=6
        ).pack(side=tk.LEFT, padx=5)

        ttk.Label(params, text="Blur kernel:").pack(side=tk.LEFT)
        self.ksize_var = tk.IntVar(value=31)
        ttk.Spinbox(
            params, from_=1, to=101,
            increment=2,
            textvariable=self.ksize_var, width=6
        ).pack(side=tk.LEFT, padx=5)

        ttk.Label(params, text="Blur length:").pack(side=tk.LEFT)
        self.length_var = tk.IntVar(value=25)
        ttk.Spinbox(
            params, from_=1, to=100,
            increment=1,
            textvariable=self.length_var, width=6
        ).pack(side=tk.LEFT, padx=5)

        ttk.Label(params, text="Blur angle:").pack(side=tk.LEFT)
        self.angle_var = tk.IntVar(value=0)
        ttk.Spinbox(
            params, from_=0, to=359,
            increment=1, wrap=True,
            textvariable=self.angle_var, width=6
        ).pack(side=tk.LEFT, padx=5)

        # images row
        panels = ttk.Frame(self.root, padding=5)
        panels.pack(fill=tk.BOTH, expand=True)

        left_frame = ttk.LabelFrame(
            panels, text="Original / Segmentation"
        )
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        right_frame = ttk.LabelFrame(
            panels, text="Processed result"
        )
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        self.original_canvas = tk.Canvas(
            left_frame, bg="#222222", highlightthickness=0
        )
        self.original_canvas.pack(fill=tk.BOTH, expand=True)

        self.result_canvas = tk.Canvas(
            right_frame, bg="#222222", highlightthickness=0
        )
        self.result_canvas.pack(fill=tk.BOTH, expand=True)

        self.original_canvas.bind(
            "<Button-1>", self.select_object
        )

        self.original_canvas.bind(
            "<Configure>",
            lambda event: self.render_original()
        )

        self.result_canvas.bind(
            "<Configure>",
            lambda event: self.render_result()
        )

        self.status_var = tk.StringVar(value="Upload an image to begin.")

        ttk.Label(
            self.root,
            textvariable=self.status_var,
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=5
        ).pack(fill=tk.X)

    def upload_file(self):
        filename = filedialog.askopenfilename(
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff"),
                ("All files", "*.*")
            ]
        )

        if not filename:
            return

        image = cv2.imread(filename)

        if image is None:
            messagebox.showerror(
                "Upload failed",
                "Could not open the selected image."
            )
            return

        self.image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        self.result = None
        self.segments = []
        self.targets = []

        self.status_var.set(f"Loaded: {filename}")

        self.original_canvas.delete("all")
        self.result_canvas.delete("all")

        self.render_original()

    def segment_image(self):
        if self.image is None:
            messagebox.showwarning(
                "No image", "Upload an image first."
            )
            return

        try:
            self.status_var.set("Segmenting image...")
            self.root.update_idletasks()

            t0 = time.perf_counter()

            self.segmenter = YoloSegmenter(
                weights="yolov8n-seg.pt",
                conf=0.25
            )

            self.segments = self.segmenter.segment(
                self.image
            )

            elapsed = (
                time.perf_counter() - t0
            ) * 1000

            self.targets = []

            self.status_var.set(
                f"Found {len(self.segments)} objects "
                f"in {elapsed:.0f} ms. Click an object to select it."
            )

            self.render_original()

            if not self.segments:
                messagebox.showinfo(
                    "Segmentation",
                    "No objects were detected."
                )

        except Exception as e:
            messagebox.showerror(
                "Segmentation failed", str(e)
            )

    def render_canvas(self, canvas, image, key):
        if image is None:
            return

        canvas.delete("all")

        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()

        if canvas_width <= 1 or canvas_height <= 1:
            return

        height, width = image.shape[:2]

        scale = min(
            canvas_width / width,
            canvas_height / height
        )

        new_width = int(width * scale)
        new_height = int(height * scale)

        offset_x = (canvas_width - new_width) // 2
        offset_y = (canvas_height - new_height) // 2

        resized = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        )

        photo = ImageTk.PhotoImage(
            Image.fromarray(resized)
        )

        self.photos[key] = photo

        canvas.create_image(
            offset_x,
            offset_y,
            image=photo,
            anchor=tk.NW
        )

        self.scales[key] = (
            scale, offset_x, offset_y
        )

    def render_original(self):
        if self.image is None:
            return

        display = self.image.copy()

        if self.segments:
            rng = np.random.default_rng(1)

            for segment in self.segments:
                color = rng.integers(60, 255, 3)

                mask = segment.mask

                display[mask] = (
                    0.5 * display[mask] +
                    0.5 * color
                ).astype(np.uint8)

        self.render_canvas(
            self.original_canvas,
            display,
            "original"
        )

        self.draw_segment_labels()

    def draw_segment_labels(self):
        if not self.segments or "original" not in self.scales:
            return

        scale, ox, oy = self.scales["original"]

        for segment in self.segments:
            x1, y1, x2, y2 = segment.bbox

            selected = segment.id in [
                s.id for s in self.targets
            ]

            color = "#00ff00" if selected else "#ffffff"

            self.original_canvas.create_rectangle(
                ox + x1 * scale,
                oy + y1 * scale,
                ox + x2 * scale,
                oy + y2 * scale,
                outline=color,
                width=2 if selected else 1
            )

            self.original_canvas.create_text(
                ox + x1 * scale,
                oy + max(y1 - 4, 8) * scale,
                text=f"#{segment.id} {segment.label} {segment.score:.2f}",
                fill="white",
                anchor=tk.SW,
                font=("Arial", 9, "bold")
            )

    def render_result(self):
        if self.result is None:
            return

        self.render_canvas(
            self.result_canvas,
            self.result,
            "result"
        )

    def select_object(self, event):
        if self.image is None or not self.segments:
            return

        if "original" not in self.scales:
            return

        scale, ox, oy = self.scales["original"]

        x = int((event.x - ox) / scale)
        y = int((event.y - oy) / scale)

        height, width = self.image.shape[:2]

        if not (0 <= x < width and 0 <= y < height):
            return

        segment = pick_at(
            self.segments, x, y
        )

        if segment is None:
            return

        selected_ids = {
            s.id for s in self.targets
        }

        if self.multi_var.get():
            if segment.id in selected_ids:
                self.targets = [
                    s for s in self.targets
                    if s.id != segment.id
                ]
            else:
                self.targets.append(segment)
        else:
            self.targets = [segment]

        self.status_var.set(
            "Selected: " + ", ".join(
                f"#{s.id} {s.label}"
                for s in self.targets
            )
        )

        self.render_original()

    def process_image(self):
        if self.image is None:
            messagebox.showwarning(
                "No image", "Upload an image first."
            )
            return

        action = self.action_var.get()

        if action != "bg-blur" and not self.targets:
            messagebox.showwarning(
                "No selection",
                "Click an object before processing."
            )
            return

        try:
            self.status_var.set("Processing...")
            self.root.update_idletasks()

            t0 = time.perf_counter()

            padding = self.padding_var.get()
            feather = self.feather_var.get()
            ksize = self.ksize_var.get()
            length = self.length_var.get()
            angle = self.angle_var.get()

            if action == "bg-blur":
                keep = (
                    self.targets
                    if self.targets
                    else self.segments
                )

                self.result = blur_background(
                    self.image,
                    keep,
                    ksize=ksize,
                    feather=feather
                )

            elif action == "gaussian-blur":
                self.result = gaussian_blur_segments(
                    self.image,
                    self.targets,
                    ksize=ksize,
                    padding=padding,
                    feather=feather
                )
                
            elif action == "motion-blur":
                self.result = motion_blur_segments(
                    self.image,
                    self.targets,
                    length=length,
                    angle=angle,
                    padding=padding,
                    feather=feather
                )

            else:
                adapter = get_adapter(
                    self.model_var.get()
                )

                self.result = deblur_segments(
                    self.image,
                    self.targets,
                    adapter,
                    padding=padding,
                    feather=feather
                )

            elapsed = (
                time.perf_counter() - t0
            ) * 1000

            self.render_result()

            self.status_var.set(
                f"{action} completed in {elapsed:.0f} ms."
            )

        except Exception as e:
            messagebox.showerror(
                "Processing failed", str(e)
            )

    def save_result(self):
        if self.result is None:
            messagebox.showwarning(
                "No result",
                "Process an image first."
            )
            return

        filename = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[
                ("PNG image", "*.png"),
                ("JPEG image", "*.jpg"),
                ("All files", "*.*")
            ]
        )

        if not filename:
            return

        try:
            cv2.imwrite(
                filename,
                cv2.cvtColor(
                    self.result,
                    cv2.COLOR_RGB2BGR
                )
            )

            self.status_var.set(
                f"Saved: {filename}"
            )

        except Exception as e:
            messagebox.showerror(
                "Save failed", str(e)
            )

if __name__ == "__main__":
    root = tk.Tk()
    app = SegmentApp(root)
    root.mainloop()