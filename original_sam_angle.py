import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np
import torch
import cv2
from segment_anything import sam_model_registry, SamPredictor
import math
import threading

# -------------------------------------------------------------
# Dynamically locate external files when running as .exe
# -------------------------------------------------------------
if getattr(sys, 'frozen', False):
    BASE_PATH = sys._MEIPASS
else:
    BASE_PATH = os.path.dirname(__file__)

# Use the bundled model from the "segment-anything" folder inside the exe
MODEL_PATH = os.path.join(BASE_PATH, "segment-anything", "sam_vit_h_4b8939.pth")

# -----------------------------------------------------------------
# ToolTip class (unchanged from your original code)
# -----------------------------------------------------------------
class ToolTip:
    """
    Basic tooltip that shows a small label near the mouse pointer
    when you hover over a widget. Closes when mouse leaves.
    This version repositions itself if it would go off-screen.
    """
    def __init__(self, widget, text, app_ref):
        self.widget = widget
        self.text = text
        self.app_ref = app_ref
        self.tip_window = None
        
        self.widget.bind("<Enter>", self.on_enter)
        self.widget.bind("<Leave>", self.on_leave)
    
    def on_enter(self, event=None):
        if not self.app_ref.tooltips_enabled:
            return
        self.tip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.attributes("-topmost", True)
        tw.configure(bg="#FFFFE0", padx=5, pady=3)
        label = tk.Label(tw, text=self.text, justify=tk.LEFT, background="#FFFFE0")
        label.pack()
        x, y = event.x_root + 20, event.y_root + 10
        tw.wm_geometry(f"+{x}+{y}")
        tw.update_idletasks()
        width = tw.winfo_width()
        height = tw.winfo_height()
        screen_width = tw.winfo_screenwidth()
        screen_height = tw.winfo_screenheight()
        if x + width > screen_width:
            x = screen_width - width - 10
        if y + height > screen_height:
            y = event.y_root - height - 10
        tw.wm_geometry(f"+{x}+{y}")

    def on_leave(self, event=None):
        if self.tip_window:
            self.tip_window.destroy()
        self.tip_window = None

def attach_tooltip(widget, text, app_ref):
    ToolTip(widget, text, app_ref)

# -----------------------------------------------------------------
# Main Application Class
# -----------------------------------------------------------------
class DarkRoundedApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AI powered by Segment-Anything Model - ANGLE FINDER PoC by Bernie Batchelor - Developer Use Only")
        
        # Track whether tooltips are enabled
        self.tooltips_enabled = True
        
        # Configure dark theme using ttk.Style
        style = ttk.Style(self)
        style.theme_use("clam")
        bg_color = "#2c2c2c"
        text_color = "#ffffff"
        style.configure(".", background=bg_color)
        style.configure("TFrame", background=bg_color)
        style.configure("TLabel", background=bg_color, foreground=text_color)
        style.configure("DarkRounded.TButton",
                        background="#444444",
                        foreground="#ffffff",
                        borderwidth=0,
                        relief="flat",
                        padding=(15, 10))
        style.map("DarkRounded.TButton",
                  background=[("active", "#555555")])
        style.configure("FailsafeDark.TLabel",
                        background=bg_color,
                        foreground="#ff0080",
                        font=("Helvetica", 12, "bold italic"))
        style.configure("Horizontal.TScale",
                        troughcolor="#333333",
                        background=bg_color)
        
        # Create frames
        self.top_frame = ttk.Frame(self, padding=10)
        self.top_frame.pack(side=tk.TOP, fill=tk.X)
        self.mid_frame = ttk.Frame(self)
        self.mid_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.bottom_frame = ttk.Frame(self, padding=10)
        self.bottom_frame.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Background gradient canvas
        self.bg_canvas = tk.Canvas(self.mid_frame, highlightthickness=0, bd=0)
        self.bg_canvas.pack(fill=tk.BOTH, expand=True)
        self.bg_canvas.bind("<Configure>", self.draw_dark_gradient)
        
        # Image canvas on top of the gradient
        self.image_canvas = tk.Canvas(self.bg_canvas, bg="#222222", highlightthickness=0)
        self.image_canvas.place(relx=0.5, rely=0.5, anchor="center")
        self.image_canvas.bind("<Button-1>", self.set_prompt)
        
        # Top buttons
        self.load_button = ttk.Button(self.top_frame, text="Load Image", command=self.load_image, style="DarkRounded.TButton")
        self.load_button.pack(side=tk.LEFT, padx=5)
        self.segment_button = ttk.Button(self.top_frame, text="Segment", command=self.run_segmentation, style="DarkRounded.TButton")
        self.segment_button.pack(side=tk.LEFT, padx=5)
        self.accept_button = ttk.Button(self.top_frame, text="Accept", command=self.accept_segmentation, style="DarkRounded.TButton")
        self.accept_button.pack(side=tk.LEFT, padx=5)
        self.retry_button = ttk.Button(self.top_frame, text="Retry", command=self.reject_segmentation, style="DarkRounded.TButton")
        self.retry_button.pack(side=tk.LEFT, padx=5)
        self.tooltip_toggle_button = ttk.Button(self.top_frame, text="Tooltips: On", command=self.toggle_tooltips, style="DarkRounded.TButton")
        self.tooltip_toggle_button.pack(side=tk.LEFT, padx=20)
        self.failsafe_label_var = tk.StringVar(value="Failsafe: Inactive")
        self.failsafe_label = ttk.Label(self.top_frame, textvariable=self.failsafe_label_var, style="FailsafeDark.TLabel")
        self.failsafe_label.pack(side=tk.LEFT, padx=20)
        self.failsafe_button = ttk.Button(self.top_frame, text="Toggle Failsafe", command=self.toggle_failsafe, style="DarkRounded.TButton", state=tk.DISABLED)
        self.failsafe_button.pack(side=tk.LEFT, padx=5)
        
        # Bottom sliders
        self.slider_frame = ttk.Frame(self.bottom_frame)
        self.slider_frame.pack(side=tk.BOTTOM, fill=tk.X)
        self.morph_k_var = tk.IntVar(value=5)
        self.canny_low_var = tk.IntVar(value=50)
        self.canny_high_var = tk.IntVar(value=150)
        self.margin_var = tk.IntVar(value=30)
        self.percentile_var = tk.IntVar(value=80)
        morph_label = ttk.Label(self.slider_frame, text="MorphK")
        morph_label.pack(side=tk.LEFT, padx=5)
        self.morph_scale = ttk.Scale(self.slider_frame, from_=1, to=15, orient=tk.HORIZONTAL, variable=self.morph_k_var, length=100)
        self.morph_scale.pack(side=tk.LEFT, padx=5)
        canny_low_label = ttk.Label(self.slider_frame, text="Canny Low")
        canny_low_label.pack(side=tk.LEFT, padx=5)
        self.canny_low_scale = ttk.Scale(self.slider_frame, from_=0, to=255, orient=tk.HORIZONTAL, variable=self.canny_low_var, length=100)
        self.canny_low_scale.pack(side=tk.LEFT, padx=5)
        canny_high_label = ttk.Label(self.slider_frame, text="Canny High")
        canny_high_label.pack(side=tk.LEFT, padx=5)
        self.canny_high_scale = ttk.Scale(self.slider_frame, from_=0, to=255, orient=tk.HORIZONTAL, variable=self.canny_high_var, length=100)
        self.canny_high_scale.pack(side=tk.LEFT, padx=5)
        margin_label = ttk.Label(self.slider_frame, text="Margin")
        margin_label.pack(side=tk.LEFT, padx=5)
        self.margin_scale = ttk.Scale(self.slider_frame, from_=0, to=200, orient=tk.HORIZONTAL, variable=self.margin_var, length=80)
        self.margin_scale.pack(side=tk.LEFT, padx=5)
        percentile_label = ttk.Label(self.slider_frame, text="Percentile")
        percentile_label.pack(side=tk.LEFT, padx=5)
        self.percentile_scale = ttk.Scale(self.slider_frame, from_=0, to=100, orient=tk.HORIZONTAL, variable=self.percentile_var, length=80)
        self.percentile_scale.pack(side=tk.LEFT, padx=5)
        
        # Attach tooltips
        attach_tooltip(self.load_button, "Load an image to analyze angles.", self)
        attach_tooltip(self.segment_button, "Use AI segmentation on your single-click prompt.", self)
        attach_tooltip(self.accept_button, "Accept the mask and measure angles.", self)
        attach_tooltip(self.retry_button, "Reject current mask and re-run segmentation.", self)
        attach_tooltip(self.tooltip_toggle_button, "Toggle tooltips on/off.", self)
        attach_tooltip(self.failsafe_button, "Mirror lines if detection is off. Disabled until a mask is processed.", self)
        attach_tooltip(morph_label, "Morphological kernel size for cleaning edges.", self)
        attach_tooltip(canny_low_label, "Lower threshold for Canny edge detection.", self)
        attach_tooltip(canny_high_label, "Upper threshold for Canny edge detection.", self)
        attach_tooltip(margin_label, "Vertical margin from the bottom to exclude in angle detection.", self)
        attach_tooltip(percentile_label, "Top portion of Y points to keep for line fitting (percentile).", self)
        
        # State variables
        self.image = None
        self.image_np = None
        self.photo = None
        self.prompt_point = None
        self.last_mask = None
        self.failsafe_triggered = False
        self.failsafe_active = False
        self.original_line_data = None
        self.failsafe_line_data = None
        
        # Initialize SAM model using the bundled checkpoint
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print("Using device:", self.device)
        self.model_type = "vit_h"
        # Use the bundled model path (in Windows the .pth file is bundled in the exe)
        self.sam = sam_model_registry[self.model_type](checkpoint=MODEL_PATH)
        self.sam.to(device=self.device)
        self.predictor = SamPredictor(self.sam)
    
    def toggle_tooltips(self):
        self.tooltips_enabled = not self.tooltips_enabled
        new_text = "Tooltips: On" if self.tooltips_enabled else "Tooltips: Off"
        self.tooltip_toggle_button.config(text=new_text)
        print("Tooltips enabled?", self.tooltips_enabled)
    
    def draw_dark_gradient(self, event=None):
        w = self.bg_canvas.winfo_width()
        h = self.bg_canvas.winfo_height()
        self.bg_canvas.delete("gradient")
        color_top = "#222222"
        color_bot = "#111111"
        def hex_to_rgb(hx):
            hx = hx.lstrip("#")
            return tuple(int(hx[i:i+2], 16) for i in (0,2,4))
        r1, g1, b1 = hex_to_rgb(color_top)
        r2, g2, b2 = hex_to_rgb(color_bot)
        for i in range(h):
            r = int(r1 + (r2 - r1) * (i/h))
            g = int(g1 + (g2 - g1) * (i/h))
            b = int(b1 + (b2 - b1) * (i/h))
            color = f"#{r:02x}{g:02x}{b:02x}"
            self.bg_canvas.create_line(0, i, w, i, fill=color, tags="gradient")
        self.image_canvas.config(width=w, height=h)
    
    def set_prompt(self, event):
        self.prompt_point = np.array([[event.x, event.y]], dtype=np.float32)
        print("Prompt set at:", self.prompt_point)
        r = 5
        self.image_canvas.delete("prompt_dot")
        self.image_canvas.create_oval(event.x - r, event.y - r, event.x + r, event.y + r,
                                       fill="red", outline="red", tags="prompt_dot")
    
    def load_image(self):
        file_path = filedialog.askopenfilename(title="Select Image",
                                               filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")])
        if not file_path:
            return
        self.image = Image.open(file_path).convert("RGB")
        self.image_np = np.array(self.image)
        self.photo = ImageTk.PhotoImage(self.image)
        w, h = self.image.size
        
        # Optionally set a minimum window size
        desired_w = w + 200
        desired_h = h + 250
        MIN_W, MIN_H = 1000, 700
        final_w = max(desired_w, MIN_W)
        final_h = max(desired_h, MIN_H)
        self.geometry(f"{final_w}x{final_h}")
        
        self.image_canvas.config(width=w, height=h)
        self.image_canvas.delete("all")
        self.image_canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.prompt_point = None
        self.last_mask = None
        self.failsafe_triggered = False
        self.failsafe_active = False
        self.failsafe_button["state"] = tk.DISABLED
        self.failsafe_label_var.set("Failsafe: Inactive")
        print("Image loaded. Window set to at least", final_w, "x", final_h)
    
    def run_segmentation(self):
        if self.image_np is None:
            print("No image loaded.")
            return
        if self.prompt_point is None:
            print("No prompt set.")
            return
        point_labels = np.ones(self.prompt_point.shape[0], dtype=np.int32)
        self.predictor.set_image(self.image_np)
        masks, scores, logits = self.predictor.predict(
            point_coords=self.prompt_point,
            point_labels=point_labels,
            multimask_output=True
        )
        if len(masks) == 0:
            print("SAM returned no mask.")
            return
        self.last_mask = masks[0]
        self.overlay_mask(self.last_mask)
    
    def overlay_mask(self, mask):
        if self.image is None:
            return
        overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
        overlay[mask] = [0, 255, 0, 128]
        base_rgba = np.array(self.image.convert("RGBA"))
        alpha = overlay[..., 3:4] / 255.0
        combined = (1 - alpha) * base_rgba + alpha * overlay
        combined = combined.astype(np.uint8)
        overlay_img = Image.fromarray(combined, mode="RGBA")
        self.photo = ImageTk.PhotoImage(overlay_img)
        self.image_canvas.delete("all")
        self.image_canvas.create_image(0, 0, anchor="nw", image=self.photo)
        if self.prompt_point is not None:
            r = 5
            px, py = self.prompt_point[0]
            self.image_canvas.create_oval(px - r, py - r, px + r, py + r,
                                          fill="red", outline="red", tags="prompt_dot")
    
    def accept_segmentation(self):
        print("Segmentation accepted.")
        if self.last_mask is None:
            print("No mask to process.")
            return
        # Retrieve parameters from sliders
        mk = max(1, self.morph_k_var.get())
        clow = self.canny_low_var.get()
        chigh = self.canny_high_var.get()
        margin = self.margin_var.get()
        pct = self.percentile_var.get()
        # Run heavy processing in a separate thread
        threading.Thread(target=self.process_mask_cv2, args=(self.last_mask, mk, clow, chigh, margin, pct), daemon=True).start()
    
    def reject_segmentation(self):
        print("Segmentation rejected.")
        self.run_segmentation()
    
    def toggle_failsafe(self):
        if not self.failsafe_triggered:
            print("Failsafe not triggered, cannot toggle.")
            return
        self.failsafe_active = not self.failsafe_active
        if self.failsafe_active and self.failsafe_line_data is not None:
            self.failsafe_label_var.set("Failsafe: Triggered (On)")
            self.after(0, lambda: self.draw_detected_lines(*self.failsafe_line_data, failsafe=True))
        else:
            self.failsafe_label_var.set("Failsafe: Triggered (Off)")
            if self.original_line_data is not None:
                self.after(0, lambda: self.draw_detected_lines(*self.original_line_data, failsafe=False))
    
    def process_mask_cv2(self, mask, morph_k=5, canny_low=50, canny_high=150, margin=30, percentile=80):
        # Reset failsafe state
        def reset_state():
            self.failsafe_triggered = False
            self.failsafe_active = False
            self.failsafe_button["state"] = tk.DISABLED
            self.failsafe_label_var.set("Failsafe: Inactive")
            self.original_line_data = None
            self.failsafe_line_data = None
        self.after(0, reset_state)
        
        mask_bin = (mask.astype(np.uint8)) * 255
        h, w = mask_bin.shape
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
        closed_mask = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, kernel)
        edges = cv2.Canny(closed_mask, canny_low, canny_high)
        edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
        
        bottom_points = []
        step = max(1, w // 500)
        for x in range(0, w, step):
            ys = np.where(edges[:, x] > 0)[0]
            if len(ys) > 0:
                yb = ys.max()
                bottom_points.append((x, yb))
        if not bottom_points:
            print("No bottom edge points found.")
            return
        bottom_points = np.array(bottom_points)
        
        abs_bot = bottom_points[:, 1].max()
        filtered = bottom_points[bottom_points[:, 1] < (abs_bot - margin)]
        if filtered.size == 0:
            filtered = bottom_points
        
        px = self.prompt_point[0, 0] if self.prompt_point is not None else w // 2
        left_pts = filtered[filtered[:, 0] < px]
        right_pts = filtered[filtered[:, 0] >= px]
        if len(left_pts) < 2:
            left_pts = bottom_points[bottom_points[:, 0] < px]
        if len(right_pts) < 2:
            right_pts = bottom_points[bottom_points[:, 0] >= px]
        
        def filter_pct(pts, p):
            if len(pts) < 2:
                return pts
            t = np.percentile(pts[:, 1], p)
            sub = pts[pts[:, 1] <= t]
            return sub if len(sub) >= 2 else pts
        
        left_pts = filter_pct(left_pts, percentile)
        right_pts = filter_pct(right_pts, percentile)
        
        try:
            m1, c1 = np.polyfit(left_pts[:, 0], left_pts[:, 1], 1)
            m2, c2 = np.polyfit(right_pts[:, 0], right_pts[:, 1], 1)
        except Exception as e:
            print("Line fit error:", e)
            return
        if abs(m1 - m2) < 1e-9:
            print("Lines are parallel.")
            return
        xi = (c2 - c1) / (m1 - m2)
        yi = m1 * xi + c1
        apex = (xi, yi)
        
        angle1 = math.degrees(math.atan(m1))
        angle2 = math.degrees(math.atan(m2))
        diff_angle = abs(angle2 - angle1)
        if diff_angle > 180:
            diff_angle = 360 - diff_angle
        top_v_angle = 180 - diff_angle
        
        sym_diff = abs(angle1 + angle2)
        failsafe_applied = False
        new_m2, new_c2 = (m2, c2)
        new_top_v_angle = top_v_angle
        
        if sym_diff > 5:
            print(f"Failsafe triggered: ~{sym_diff:.1f}° off vertical mirror.")
            self.failsafe_triggered = True
            failsafe_applied = True
            new_m2 = -m1
            new_c2 = yi - (new_m2 * xi)
            angle2b = math.degrees(math.atan(new_m2))
            diff2 = abs(angle2b - angle1)
            if diff2 > 180:
                diff2 = 360 - diff2
            new_top_v_angle = 180 - diff2
            print(f"Right line mirrored => new angle = {new_top_v_angle:.1f}°")
        
        # Schedule GUI updates for drawing lines and updating state on the main thread
        def update_gui():
            self.original_line_data = (m1, c1, m2, c2, apex, top_v_angle)
            if failsafe_applied:
                self.failsafe_line_data = (m1, c1, new_m2, new_c2, apex, new_top_v_angle)
                self.failsafe_triggered = True
                self.failsafe_active = True
                self.failsafe_button["state"] = tk.NORMAL
                self.failsafe_label_var.set("Failsafe: Triggered (On)")
                self.draw_detected_lines(m1, c1, new_m2, new_c2, apex, new_top_v_angle, failsafe=True)
            else:
                self.draw_detected_lines(m1, c1, m2, c2, apex, top_v_angle, failsafe=False)
        self.after(0, update_gui)
    
    def draw_detected_lines(self, m1, c1, m2, c2, apex, angle, failsafe=False):
        if self.image is None:
            return
        image_cv = np.array(self.image)
        image_cv = cv2.cvtColor(image_cv, cv2.COLOR_RGB2BGR)
        h, w, _ = image_cv.shape
        def draw_line(img, slope, intercept, color=(255, 0, 0), thickness=2):
            x0, x1 = 0, w
            y0 = slope * x0 + intercept
            y1 = slope * x1 + intercept
            cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), color, thickness)
        draw_line(image_cv, m1, c1, color=(0, 0, 255) if failsafe else (255, 0, 0))
        draw_line(image_cv, m2, c2, color=(0, 0, 255) if failsafe else (255, 0, 0))
        xi, yi = apex
        cv2.circle(image_cv, (int(xi), int(yi)), 6, (0, 255, 0), -1)
        text_str = f"{angle:.1f} deg"
        if failsafe:
            text_str += " (failsafe)"
        cv2.putText(image_cv, text_str, (int(xi) + 10, int(yi) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
        result_img = Image.fromarray(image_cv)
        self.photo = ImageTk.PhotoImage(result_img)
        self.image_canvas.delete("all")
        self.image_canvas.create_image(0, 0, anchor="nw", image=self.photo)
        if self.prompt_point is not None:
            r = 5
            px, py = self.prompt_point[0]
            self.image_canvas.create_oval(px - r, py - r, px + r, py + r,
                                          fill="red", outline="red", tags="prompt_dot")

if __name__ == "__main__":
    app = DarkRoundedApp()
    app.mainloop()
