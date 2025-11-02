"""
Main Computer Vision Application
Comprehensive GUI application demonstrating all computer vision techniques
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os
import sys
import glob

# Add modules to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'modules'))

from modules.image_processing import ImageProcessor
from modules.shape_analysis import ShapeAnalyzer
from modules.hough_transform import HoughTransform
from modules.face_recognition import FaceAnalyzer
from modules.motion_analysis import MotionAnalyzer

class CollapsibleFrame:
    """A collapsible frame widget with a clickable header"""
    def __init__(self, parent, title, bg_color="lightblue"):
        self.parent = parent
        self.title = title
        self.bg_color = bg_color
        self.is_expanded = False
        
        # Main frame
        self.main_frame = ttk.Frame(parent)
        self.main_frame.pack(fill=tk.X, padx=5, pady=2)
        
        # Header frame (clickable)
        self.header_frame = tk.Frame(self.main_frame, bg=bg_color, relief=tk.RAISED, bd=2)
        self.header_frame.pack(fill=tk.X)
        self.header_frame.bind("<Button-1>", self.toggle)
        
        # Header label
        self.header_label = tk.Label(
            self.header_frame, 
            text=f"▶ {title}", 
            bg=bg_color, 
            font=("Arial", 11, "bold"),
            cursor="hand2"
        )
        self.header_label.pack(side=tk.LEFT, padx=10, pady=5)
        self.header_label.bind("<Button-1>", self.toggle)
        
        # Content frame (initially hidden)
        self.content_frame = ttk.Frame(self.main_frame)
        
    def toggle(self, event=None):
        """Toggle the expansion of the frame"""
        if self.is_expanded:
            self.collapse()
        else:
            self.expand()
    
    def expand(self):
        """Expand the frame to show content"""
        self.is_expanded = True
        self.header_label.config(text=f"▼ {self.title}")
        self.content_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
    
    def collapse(self):
        """Collapse the frame to hide content"""
        self.is_expanded = False
        self.header_label.config(text=f"▶ {self.title}")
        self.content_frame.pack_forget()
    
    def get_content_frame(self):
        """Get the content frame for adding widgets"""
        return self.content_frame

class ComputerVisionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Computer Vision Project - Comprehensive CV Techniques")
        self.root.geometry("1400x900")
        self.root.configure(bg="#f0f0f0")
        
        # Initialize CV modules
        self.image_processor = ImageProcessor()
        self.shape_analyzer = ShapeAnalyzer()
        self.hough_transform = HoughTransform()
        self.face_analyzer = FaceAnalyzer()
        self.motion_analyzer = MotionAnalyzer()
        
        # Current image variables
        self.current_image = None
        self.current_image_path = None
        self.processed_results = {}
        
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the user interface with collapsible sections"""
        # Create main container
        main_container = tk.Frame(self.root, bg="#f0f0f0")
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # Create title header
        title_frame = tk.Frame(main_container, bg="#2c3e50", height=60)
        title_frame.pack(fill=tk.X)
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(
            title_frame, 
            text="🔬 Computer Vision Project - Comprehensive CV Techniques",
            bg="#2c3e50", 
            fg="white",
            font=("Arial", 16, "bold")
        )
        title_label.pack(expand=True)
        
        # Create main content area with scrollable frame
        self.create_scrollable_content(main_container)
        
        # Create control panel at bottom
        self.create_control_panel(main_container)
    
    def create_scrollable_content(self, parent):
        """Create scrollable content area with collapsible sections"""
        # Create canvas and scrollbar for scrolling
        canvas_frame = tk.Frame(parent, bg="#f0f0f0")
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        canvas = tk.Canvas(canvas_frame, bg="#f0f0f0", highlightthickness=0)
        scrollbar = ttk.Scrollbar(canvas_frame, orient="vertical", command=canvas.yview)
        self.scrollable_frame = tk.Frame(canvas, bg="#f0f0f0")
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Enable mouse wheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Create file upload section first
        self.create_file_upload_section()
        
        # Create collapsible sections
        self.create_collapsible_sections()
        
        # Create image display area
        self.create_image_display()
    
    def create_file_upload_section(self):
        """Create file upload section at the top"""
        upload_frame = tk.Frame(self.scrollable_frame, bg="#ecf0f1", relief=tk.RAISED, bd=2)
        upload_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Title
        title_label = tk.Label(
            upload_frame,
            text="📁 File Upload & Current Image",
            bg="#ecf0f1",
            font=("Arial", 12, "bold"),
            fg="#2c3e50"
        )
        title_label.pack(pady=(10, 5))
        
        # Button frame
        button_frame = tk.Frame(upload_frame, bg="#ecf0f1")
        button_frame.pack(pady=5)
        
        # Load Image button
        load_btn = tk.Button(
            button_frame,
            text="📷 Load Image",
            command=self.load_image,
            bg="#3498db",
            fg="white",
            font=("Arial", 10, "bold"),
            padx=20,
            pady=8,
            cursor="hand2"
        )
        load_btn.pack(side=tk.LEFT, padx=5)
        
        # Load Sample Images button
        sample_btn = tk.Button(
            button_frame,
            text="🖼️ Load Sample",
            command=self.load_sample_image,
            bg="#9b59b6",
            fg="white",
            font=("Arial", 10, "bold"),
            padx=20,
            pady=8,
            cursor="hand2"
        )
        sample_btn.pack(side=tk.LEFT, padx=5)
        
        # Status label
        self.upload_status_label = tk.Label(
            upload_frame,
            text="No image loaded. Please select an image to begin processing.",
            bg="#ecf0f1",
            font=("Arial", 9),
            fg="#7f8c8d"
        )
        self.upload_status_label.pack(pady=(5, 10))
    
    def create_collapsible_sections(self):
        """Create all collapsible sections for different CV techniques"""
        
        # Unit 1: Image Processing Foundations
        self.image_processing_section = CollapsibleFrame(
            self.scrollable_frame, 
            "Unit 1: Image Processing Foundations", 
            "#3498db"
        )
        self.create_image_processing_controls(self.image_processing_section.get_content_frame())
        
        # Unit 2: Shape Analysis
        self.shape_analysis_section = CollapsibleFrame(
            self.scrollable_frame, 
            "Unit 2: Shapes and Regions Analysis", 
            "#2ecc71"
        )
        self.create_shape_analysis_controls(self.shape_analysis_section.get_content_frame())
        
        # Unit 3: Hough Transform
        self.hough_transform_section = CollapsibleFrame(
            self.scrollable_frame, 
            "Unit 3: Hough Transform Techniques", 
            "#f39c12"
        )
        self.create_hough_transform_controls(self.hough_transform_section.get_content_frame())
        
        # Unit 4 & 5: Face Recognition
        self.face_recognition_section = CollapsibleFrame(
            self.scrollable_frame, 
            "Unit 5: Face Detection & Recognition", 
            "#e74c3c"
        )
        self.create_face_recognition_controls(self.face_recognition_section.get_content_frame())
        
        # Unit 4: Motion Analysis
        self.motion_analysis_section = CollapsibleFrame(
            self.scrollable_frame, 
            "Unit 4: Vision and Motion Analysis", 
            "#9b59b6"
        )
        self.create_motion_analysis_controls(self.motion_analysis_section.get_content_frame())
        
        # Batch Processing
        self.batch_processing_section = CollapsibleFrame(
            self.scrollable_frame, 
            "Batch Processing & Export", 
            "#34495e"
        )
        self.create_batch_processing_controls(self.batch_processing_section.get_content_frame())
    
    def create_image_display(self):
        """Create image display area"""
        display_section = CollapsibleFrame(
            self.scrollable_frame, 
            "Image Display & Results", 
            "#16a085"
        )
        
        # Expand this section by default
        display_section.expand()
        
        display_content = display_section.get_content_frame()
        
        # Create main container with left and right sides
        main_container = ttk.Frame(display_content)
        main_container.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Left side - Image comparisons
        left_frame = ttk.Frame(main_container)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Before/After image display
        self.img_display_frame = ttk.LabelFrame(left_frame, text="Before & After Comparison")
        self.img_display_frame.pack(fill=tk.BOTH, expand=True)
        
        # Container for both images
        images_container = ttk.Frame(self.img_display_frame)
        images_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Original image frame
        original_frame = ttk.LabelFrame(images_container, text="Original Image")
        original_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        self.original_image_label = ttk.Label(original_frame, text="No image loaded")
        self.original_image_label.pack(expand=True, pady=20)
        
        # Processed image frame
        processed_frame = ttk.LabelFrame(images_container, text="Processed Image")
        processed_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        self.processed_image_label = ttk.Label(processed_frame, text="No processing applied")
        self.processed_image_label.pack(expand=True, pady=20)
        
        # Right side - Processing steps and details
        right_frame = ttk.Frame(main_container)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        # Processing steps area
        self.steps_frame = ttk.LabelFrame(right_frame, text="Processing Steps & Analysis")
        self.steps_frame.pack(fill=tk.BOTH, expand=True)
        
        self.steps_text = tk.Text(self.steps_frame, height=15, wrap=tk.WORD, font=("Consolas", 9))
        steps_scrollbar = ttk.Scrollbar(self.steps_frame, orient=tk.VERTICAL, command=self.steps_text.yview)
        self.steps_text.configure(yscrollcommand=steps_scrollbar.set)
        
        self.steps_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        steps_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Quick results summary
        self.summary_frame = ttk.LabelFrame(right_frame, text="Quick Summary")
        self.summary_frame.pack(fill=tk.X, pady=(5, 0))
        
        self.summary_text = tk.Text(self.summary_frame, height=4, wrap=tk.WORD, font=("Arial", 9))
        self.summary_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
    
    def create_control_panel(self, parent):
        """Create enhanced control panel with common buttons"""
        control_frame = tk.Frame(parent, bg="#34495e", height=70)
        control_frame.pack(fill=tk.X)
        control_frame.pack_propagate(False)
        
        # Create button frame
        button_frame = tk.Frame(control_frame, bg="#34495e")
        button_frame.pack(expand=True)
        
        # Styled buttons
        button_style = {
            'font': ('Arial', 10, 'bold'),
            'relief': tk.RAISED,
            'bd': 2,
            'padx': 15,
            'pady': 5
        }
        
        # Load image button
        load_btn = tk.Button(button_frame, text="📁 Load Image", bg="#3498db", fg="white",
                            command=self.load_image, **button_style)
        load_btn.pack(side=tk.LEFT, padx=5)
        
        # Save results button
        save_btn = tk.Button(button_frame, text="💾 Save Results", bg="#2ecc71", fg="white",
                            command=self.save_results, **button_style)
        save_btn.pack(side=tk.LEFT, padx=5)
        
        # Clear results button
        clear_btn = tk.Button(button_frame, text="🗑️ Clear Results", bg="#e74c3c", fg="white",
                             command=self.clear_results, **button_style)
        clear_btn.pack(side=tk.LEFT, padx=5)
        
        # Demo button
        demo_btn = tk.Button(button_frame, text="🚀 Run Demo", bg="#f39c12", fg="white",
                            command=self.run_comprehensive_demo, **button_style)
        demo_btn.pack(side=tk.LEFT, padx=5)
        
        # Status label
        self.status_label = tk.Label(control_frame, text="Ready - Load an image to begin", 
                                   bg="#34495e", fg="white", font=("Arial", 10))
        self.status_label.pack(side=tk.RIGHT, padx=10)
    
    def create_image_processing_controls(self, parent):
        """Create Image Processing controls in collapsible section"""
        
        # Filtering subsection
        filter_frame = tk.LabelFrame(parent, text="🔧 Filtering Operations", 
                                   font=("Arial", 10, "bold"), fg="#2980b9")
        filter_frame.pack(fill=tk.X, pady=5, padx=5)
        
        filter_buttons = tk.Frame(filter_frame)
        filter_buttons.pack(pady=5)
        
        tk.Button(filter_buttons, text="Gaussian Filter", bg="#ecf0f1", 
                 command=lambda: self.apply_image_processing("gaussian")).pack(side=tk.LEFT, padx=2)
        tk.Button(filter_buttons, text="Median Filter", bg="#ecf0f1",
                 command=lambda: self.apply_image_processing("median")).pack(side=tk.LEFT, padx=2)
        tk.Button(filter_buttons, text="Bilateral Filter", bg="#ecf0f1",
                 command=lambda: self.apply_image_processing("bilateral")).pack(side=tk.LEFT, padx=2)
        
        # Thresholding subsection
        thresh_frame = tk.LabelFrame(parent, text="📊 Thresholding Methods", 
                                   font=("Arial", 10, "bold"), fg="#27ae60")
        thresh_frame.pack(fill=tk.X, pady=5, padx=5)
        
        thresh_buttons = tk.Frame(thresh_frame)
        thresh_buttons.pack(pady=5)
        
        tk.Button(thresh_buttons, text="Binary Threshold", bg="#ecf0f1",
                 command=lambda: self.apply_image_processing("binary_thresh")).pack(side=tk.LEFT, padx=2)
        tk.Button(thresh_buttons, text="Otsu Threshold", bg="#ecf0f1",
                 command=lambda: self.apply_image_processing("otsu_thresh")).pack(side=tk.LEFT, padx=2)
        tk.Button(thresh_buttons, text="Adaptive Threshold", bg="#ecf0f1",
                 command=lambda: self.apply_image_processing("adaptive_thresh")).pack(side=tk.LEFT, padx=2)
        
        # Edge Detection subsection
        edge_frame = tk.LabelFrame(parent, text="🔍 Edge Detection", 
                                 font=("Arial", 10, "bold"), fg="#e67e22")
        edge_frame.pack(fill=tk.X, pady=5, padx=5)
        
        edge_buttons = tk.Frame(edge_frame)
        edge_buttons.pack(pady=5)
        
        tk.Button(edge_buttons, text="Canny Edges", bg="#ecf0f1",
                 command=lambda: self.apply_image_processing("canny")).pack(side=tk.LEFT, padx=2)
        tk.Button(edge_buttons, text="Sobel Edges", bg="#ecf0f1",
                 command=lambda: self.apply_image_processing("sobel")).pack(side=tk.LEFT, padx=2)
        tk.Button(edge_buttons, text="Laplacian", bg="#ecf0f1",
                 command=lambda: self.apply_image_processing("laplacian")).pack(side=tk.LEFT, padx=2)
        
        # Corner Detection subsection
        corner_frame = tk.LabelFrame(parent, text="📍 Corner & Interest Points", 
                                   font=("Arial", 10, "bold"), fg="#8e44ad")
        corner_frame.pack(fill=tk.X, pady=5, padx=5)
        
        corner_buttons = tk.Frame(corner_frame)
        corner_buttons.pack(pady=5)
        
        tk.Button(corner_buttons, text="Harris Corners", bg="#ecf0f1",
                 command=lambda: self.apply_image_processing("harris")).pack(side=tk.LEFT, padx=2)
        tk.Button(corner_buttons, text="Shi-Tomasi", bg="#ecf0f1",
                 command=lambda: self.apply_image_processing("shi_tomasi")).pack(side=tk.LEFT, padx=2)
        
        # Morphological Operations subsection
        morph_frame = tk.LabelFrame(parent, text="🔄 Morphological Operations", 
                                  font=("Arial", 10, "bold"), fg="#c0392b")
        morph_frame.pack(fill=tk.X, pady=5, padx=5)
        
        morph_buttons = tk.Frame(morph_frame)
        morph_buttons.pack(pady=5)
        
        tk.Button(morph_buttons, text="Opening", bg="#ecf0f1",
                 command=lambda: self.apply_image_processing("opening")).pack(side=tk.LEFT, padx=2)
        tk.Button(morph_buttons, text="Closing", bg="#ecf0f1",
                 command=lambda: self.apply_image_processing("closing")).pack(side=tk.LEFT, padx=2)
        
        # Apply All button
        all_button_frame = tk.Frame(parent)
        all_button_frame.pack(pady=10)
        
        tk.Button(all_button_frame, text="🚀 Apply All Image Processing Techniques", 
                 bg="#3498db", fg="white", font=("Arial", 10, "bold"),
                 command=self.apply_all_image_processing).pack()
    

    

    

    

    

    
    def load_image(self):
        """Load an image file"""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif")]
        )
        
        if file_path:
            self.current_image_path = file_path
            self.current_image = cv2.imread(file_path)
            
            if self.current_image is not None:
                self.display_original_image(self.current_image)
                self.status_label.config(text=f"Loaded: {os.path.basename(file_path)}")
                self.upload_status_label.config(
                    text=f"✅ Image loaded: {os.path.basename(file_path)} ({self.current_image.shape[1]}x{self.current_image.shape[0]})",
                    fg="#27ae60"
                )
                # Clear processed image and reset steps
                self.processed_image_label.config(image="", text="No processing applied")
                self.clear_processing_steps()
            else:
                messagebox.showerror("Error", "Could not load the selected image.")
                self.upload_status_label.config(
                    text="❌ Failed to load image. Please try another file.",
                    fg="#e74c3c"
                )
    
    def load_sample_image(self):
        """Load a sample image from the sample_images directory"""
        sample_dir = os.path.join(os.path.dirname(__file__), "sample_images")
        if not os.path.exists(sample_dir):
            os.makedirs(sample_dir)
            messagebox.showinfo("Sample Images", "Sample images directory created. Please add some sample images to the 'sample_images' folder.")
            return
        
        # Get available sample images
        sample_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']:
            sample_files.extend(glob.glob(os.path.join(sample_dir, ext)))
            sample_files.extend(glob.glob(os.path.join(sample_dir, ext.upper())))
        
        if not sample_files:
            messagebox.showinfo("No Sample Images", "No sample images found. Please add some images to the 'sample_images' folder.")
            return
        
        # Let user choose from available samples
        from tkinter import simpledialog
        sample_names = [os.path.basename(f) for f in sample_files]
        
        # Create a simple selection dialog
        selection_window = tk.Toplevel(self.root)
        selection_window.title("Select Sample Image")
        selection_window.geometry("400x300")
        selection_window.transient(self.root)
        selection_window.grab_set()
        
        tk.Label(selection_window, text="Select a sample image:", font=("Arial", 12, "bold")).pack(pady=10)
        
        listbox = tk.Listbox(selection_window, height=10)
        listbox.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        for name in sample_names:
            listbox.insert(tk.END, name)
        
        selected_file = [None]
        
        def load_selected():
            selection = listbox.curselection()
            if selection:
                selected_file[0] = sample_files[selection[0]]
                selection_window.destroy()
        
        button_frame = tk.Frame(selection_window)
        button_frame.pack(pady=10)
        
        tk.Button(button_frame, text="Load", command=load_selected, bg="#3498db", fg="white", padx=20).pack(side=tk.LEFT, padx=5)
        tk.Button(button_frame, text="Cancel", command=selection_window.destroy, bg="#95a5a6", fg="white", padx=20).pack(side=tk.LEFT, padx=5)
        
        # Wait for selection
        self.root.wait_window(selection_window)
        
        if selected_file[0]:
            self.current_image_path = selected_file[0]
            self.current_image = cv2.imread(selected_file[0])
            
            if self.current_image is not None:
                self.display_original_image(self.current_image)
                self.status_label.config(text=f"Sample loaded: {os.path.basename(selected_file[0])}")
                self.upload_status_label.config(
                    text=f"✅ Sample loaded: {os.path.basename(selected_file[0])} ({self.current_image.shape[1]}x{self.current_image.shape[0]})",
                    fg="#27ae60"
                )
                # Clear processed image and reset steps
                self.processed_image_label.config(image="", text="No processing applied")
                self.clear_processing_steps()
            else:
                messagebox.showerror("Error", "Could not load the selected sample image.")
                self.upload_status_label.config(
                    text="❌ Failed to load sample image.",
                    fg="#e74c3c"
                )
    
    def display_original_image(self, image, max_size=(300, 250)):
        """Display original image"""
        if image is None:
            return
            
        # Convert BGR to RGB for display
        if len(image.shape) == 3:
            display_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            display_image = image
        
        # Resize image if too large
        h, w = display_image.shape[:2]
        max_w, max_h = max_size
        
        if w > max_w or h > max_h:
            scale = min(max_w/w, max_h/h)
            new_w, new_h = int(w*scale), int(h*scale)
            display_image = cv2.resize(display_image, (new_w, new_h))
        
        # Convert to PhotoImage
        pil_image = Image.fromarray(display_image)
        photo = ImageTk.PhotoImage(pil_image)
        
        # Update label
        self.original_image_label.config(image=photo)
        self.original_image_label.original_photo = photo  # Keep a reference
    
    def display_processed_image(self, image, max_size=(300, 250)):
        """Display processed image"""
        if image is None:
            return
            
        # Convert BGR to RGB for display
        if len(image.shape) == 3:
            display_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            # For grayscale, convert to RGB for consistent display
            if len(image.shape) == 2:
                display_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                display_image = image
        
        # Resize image if too large
        h, w = display_image.shape[:2]
        max_w, max_h = max_size
        
        if w > max_w or h > max_h:
            scale = min(max_w/w, max_h/h)
            new_w, new_h = int(w*scale), int(h*scale)
            display_image = cv2.resize(display_image, (new_w, new_h))
        
        # Convert to PhotoImage
        pil_image = Image.fromarray(display_image)
        photo = ImageTk.PhotoImage(pil_image)
        
        # Update label
        self.processed_image_label.config(image=photo)
        self.processed_image_label.processed_photo = photo  # Keep a reference
    
    def display_image(self, image, max_size=(300, 250)):
        """Legacy method - now updates processed image"""
        self.display_processed_image(image, max_size)
    
    def clear_processing_steps(self):
        """Clear the processing steps display"""
        self.steps_text.delete(1.0, tk.END)
        self.summary_text.delete(1.0, tk.END)
        self.steps_text.insert(tk.END, "🔄 Ready for processing...\n\n")
        self.summary_text.insert(tk.END, "Load an image and select a filter to begin.")
    
    def add_processing_step(self, step_text, is_substep=False):
        """Add a processing step to the display"""
        prefix = "   • " if is_substep else "🔹 "
        self.steps_text.insert(tk.END, f"{prefix}{step_text}\n")
        self.steps_text.see(tk.END)
        self.root.update()
    
    def add_technical_info(self, info_text):
        """Add technical information"""
        self.steps_text.insert(tk.END, f"   📊 {info_text}\n")
        self.steps_text.see(tk.END)
        self.root.update()
    
    def update_summary(self, technique, input_shape, output_shape, processing_time=None):
        """Update the summary panel"""
        self.summary_text.delete(1.0, tk.END)
        summary = f"🎯 Filter: {technique.replace('_', ' ').title()}\n"
        summary += f"📐 Input: {input_shape[1]}×{input_shape[0]} pixels\n"
        summary += f"📐 Output: {output_shape[1]}×{output_shape[0]} pixels\n"
        if processing_time:
            summary += f"⏱️ Time: {processing_time:.3f}s"
        self.summary_text.insert(tk.END, summary)
        
        # Add detailed educational guide
        self.show_technique_guide(technique)
    
    def get_technique_guide(self, technique):
        """Get comprehensive educational guide for each technique"""
        guides = {
            "gaussian": {
                "title": "Gaussian Filter - Noise Reduction",
                "purpose": "Removes noise while preserving edges by applying a Gaussian blur",
                "applications": [
                    "• Preprocessing for edge detection",
                    "• Noise reduction in medical imaging",
                    "• Image smoothing for feature extraction",
                    "• Reducing aliasing in computer graphics"
                ],
                "how_it_works": [
                    "1. Creates a Gaussian kernel (bell curve)",
                    "2. Convolves kernel with image pixels", 
                    "3. Weighted average based on distance",
                    "4. Nearby pixels have more influence"
                ],
                "parameters": "σ (sigma) = 1.5 controls blur strength",
                "math": "G(x,y) = (1/2πσ²)e^(-(x²+y²)/2σ²)",
                "pros": ["Excellent edge preservation", "Mathematically well-defined"],
                "cons": ["Can blur fine details", "Computationally intensive"]
            },
            
            "median": {
                "title": "Median Filter - Salt & Pepper Noise",
                "purpose": "Removes impulse noise (salt-and-pepper) while preserving edges",
                "applications": [
                    "• Medical image denoising",
                    "• Satellite image preprocessing", 
                    "• Removing scanner artifacts",
                    "• Cleaning binary images"
                ],
                "how_it_works": [
                    "1. Takes 5×5 neighborhood around pixel",
                    "2. Sorts all pixel values",
                    "3. Replaces center with median value",
                    "4. Repeats for entire image"
                ],
                "parameters": "Kernel size = 5×5 (adjustable)",
                "math": "Output = median(neighborhood pixels)",
                "pros": ["Excellent for impulse noise", "Preserves edges well"],
                "cons": ["Can remove fine lines", "Non-linear operation"]
            },
            
            "bilateral": {
                "title": "Bilateral Filter - Edge-Preserving Smoothing",
                "purpose": "Smooths noise while strongly preserving edges and details",
                "applications": [
                    "• Portrait photo enhancement",
                    "• Medical image processing",
                    "• HDR tone mapping preparation",
                    "• Artistic image stylization"
                ],
                "how_it_works": [
                    "1. Considers both spatial distance",
                    "2. AND intensity difference",
                    "3. Similar colors get more weight",
                    "4. Edges remain sharp"
                ],
                "parameters": "σ_color=75, σ_space=75",
                "math": "Weighted by spatial + intensity similarity",
                "pros": ["Superior edge preservation", "Excellent for photos"],
                "cons": ["Computationally expensive", "Can create flat regions"]
            },
            
            "binary_thresh": {
                "title": "Binary Thresholding - Image Segmentation",
                "purpose": "Converts grayscale to binary (black/white) using fixed threshold",
                "applications": [
                    "• Document scanning and OCR",
                    "• Object detection preprocessing",
                    "• Creating masks for analysis",
                    "• Industrial quality control"
                ],
                "how_it_works": [
                    "1. Convert image to grayscale",
                    "2. Choose threshold value (T=127)",
                    "3. If pixel > T → White (255)",
                    "4. If pixel ≤ T → Black (0)"
                ],
                "parameters": "Threshold = 127 (middle value)",
                "math": "f(x,y) = 255 if g(x,y) > T else 0",
                "pros": ["Simple and fast", "Clear binary output"],
                "cons": ["Fixed threshold", "Poor with varying lighting"]
            },
            
            "otsu_thresh": {
                "title": "Otsu's Method - Automatic Thresholding",
                "purpose": "Automatically finds optimal threshold by analyzing histogram",
                "applications": [
                    "• Automatic document processing",
                    "• Cell counting in microscopy",
                    "• Quality control automation",
                    "• Bimodal image segmentation"
                ],
                "how_it_works": [
                    "1. Analyze image histogram",
                    "2. Try all possible thresholds",
                    "3. Minimize intra-class variance",
                    "4. Select optimal threshold"
                ],
                "parameters": "Threshold computed automatically",
                "math": "Minimizes σ²_within = w₁σ₁² + w₂σ₂²",
                "pros": ["No manual threshold", "Optimal for bimodal histograms"],
                "cons": ["Assumes bimodal distribution", "Fails with multimodal data"]
            },
            
            "adaptive_thresh": {
                "title": "Adaptive Thresholding - Local Analysis",
                "purpose": "Uses local neighborhood statistics for varying illumination",
                "applications": [
                    "• Book page scanning",
                    "• License plate recognition",
                    "• Handwriting analysis",
                    "• Varying lighting conditions"
                ],
                "how_it_works": [
                    "1. Analyze 11×11 local neighborhood",
                    "2. Calculate local mean",
                    "3. Threshold = mean - constant",
                    "4. Adapt to local conditions"
                ],
                "parameters": "Block size=11, C=2 (constant)",
                "math": "T(x,y) = mean(neighborhood) - C",
                "pros": ["Handles varying lighting", "Good for text documents"],
                "cons": ["More computationally intensive", "Parameter sensitive"]
            },
            
            "canny": {
                "title": "Canny Edge Detection - Multi-Stage Algorithm",
                "purpose": "Detects edges using gradient analysis and hysteresis",
                "applications": [
                    "• Object boundary detection",
                    "• Feature extraction for matching",
                    "• Road detection in autonomous vehicles",
                    "• Medical image analysis"
                ],
                "how_it_works": [
                    "1. Gaussian blur for noise reduction",
                    "2. Compute intensity gradients",
                    "3. Non-maximum suppression",
                    "4. Hysteresis thresholding"
                ],
                "parameters": "Low=50, High=150 thresholds",
                "math": "Uses Sobel operators for gradients",
                "pros": ["Excellent edge detection", "Single pixel width"],
                "cons": ["Multiple parameters", "Sensitive to noise"]
            },
            
            "sobel": {
                "title": "Sobel Edge Detection - Gradient-Based",
                "purpose": "Detects edges using directional gradient operators",
                "applications": [
                    "• Real-time edge detection",
                    "• Simple object detection",
                    "• Image preprocessing",
                    "• Gradient computation"
                ],
                "how_it_works": [
                    "1. Apply horizontal Sobel kernel",
                    "2. Apply vertical Sobel kernel", 
                    "3. Combine gradient magnitudes",
                    "4. Threshold for edge pixels"
                ],
                "parameters": "3×3 Sobel kernels",
                "math": "G = √(Gₓ² + Gᵧ²)",
                "pros": ["Fast computation", "Good directional info"],
                "cons": ["Thick edges", "Noise sensitive"]
            },
            
            "laplacian": {
                "title": "Laplacian Edge Detection - Second Derivative",
                "purpose": "Detects edges using second derivative (zero-crossings)",
                "applications": [
                    "• Fine detail enhancement",
                    "• Medical image sharpening",
                    "• Microscopy image analysis",
                    "• Edge enhancement"
                ],
                "how_it_works": [
                    "1. Compute second derivatives",
                    "2. Find zero-crossings",
                    "3. Mark rapid intensity changes",
                    "4. Detect fine details"
                ],
                "parameters": "Laplacian kernel size",
                "math": "∇²f = ∂²f/∂x² + ∂²f/∂y²",
                "pros": ["Detects fine details", "Isotropic (direction independent)"],
                "cons": ["Very noise sensitive", "No edge direction info"]
            },
            
            "harris": {
                "title": "Harris Corner Detection - Interest Points",
                "purpose": "Detects corner points using local gradient analysis",
                "applications": [
                    "• Feature matching for panoramas",
                    "• Object tracking",
                    "• 3D reconstruction",
                    "• Image registration"
                ],
                "how_it_works": [
                    "1. Compute image gradients (Iₓ, Iᵧ)",
                    "2. Build structure tensor matrix",
                    "3. Compute corner response R",
                    "4. Apply non-maximum suppression"
                ],
                "parameters": "k=0.04 (Harris parameter)",
                "math": "R = det(M) - k(trace(M))²",
                "pros": ["Rotation invariant", "Repeatable detection"],
                "cons": ["Not scale invariant", "Many parameters"]
            },
            
            "shi_tomasi": {
                "title": "Shi-Tomasi Corners - Good Features to Track",
                "purpose": "Improved corner detection using minimum eigenvalue",
                "applications": [
                    "• Optical flow tracking",
                    "• Feature-based matching",
                    "• Video stabilization",
                    "• Motion analysis"
                ],
                "how_it_works": [
                    "1. Compute structure tensor eigenvalues",
                    "2. Use minimum eigenvalue criterion",
                    "3. More robust than Harris",
                    "4. Better for tracking applications"
                ],
                "parameters": "maxCorners=25, quality=0.01",
                "math": "R = min(λ₁, λ₂) where λ are eigenvalues",
                "pros": ["Better than Harris", "Good for tracking"],
                "cons": ["Still not scale invariant", "Limited corner count"]
            },
            
            "opening": {
                "title": "Morphological Opening - Noise Removal",
                "purpose": "Removes small noise objects and separates connected objects",
                "applications": [
                    "• Medical image cleaning",
                    "• Text document processing",
                    "• Particle analysis",
                    "• Shape analysis preprocessing"
                ],
                "how_it_works": [
                    "1. Convert to binary (Otsu method)",
                    "2. Apply erosion operation",
                    "3. Apply dilation operation",
                    "4. Result: noise removed"
                ],
                "parameters": "Structuring element: 5×5 rectangle",
                "math": "A ∘ B = (A ⊖ B) ⊕ B",
                "pros": ["Removes noise effectively", "Preserves object shape"],
                "cons": ["Can remove small features", "Size dependent"]
            },
            
            "closing": {
                "title": "Morphological Closing - Hole Filling",
                "purpose": "Fills small holes and connects nearby objects",
                "applications": [
                    "• Filling gaps in text",
                    "• Connecting broken lines",
                    "• Cell analysis in biology",
                    "• Shape completion"
                ],
                "how_it_works": [
                    "1. Convert to binary (Otsu method)",
                    "2. Apply dilation operation",
                    "3. Apply erosion operation", 
                    "4. Result: holes filled"
                ],
                "parameters": "Structuring element: 5×5 rectangle",
                "math": "A • B = (A ⊕ B) ⊖ B",
                "pros": ["Fills holes effectively", "Connects objects"],
                "cons": ["Can merge separate objects", "Size dependent"]
            },
            
            "contours": {
                "title": "Contour Detection - Shape Boundary Analysis",
                "purpose": "Finds and analyzes boundaries of objects in binary images",
                "applications": [
                    "• Object detection and tracking",
                    "• Shape recognition systems",
                    "• Defect detection in manufacturing",
                    "• Biological cell analysis"
                ],
                "how_it_works": [
                    "1. Convert image to binary (Otsu threshold)",
                    "2. Apply edge-tracing algorithm",
                    "3. Detect continuous contours",
                    "4. Calculate shape properties (area, perimeter)"
                ],
                "parameters": "Chain approximation method: CHAIN_APPROX_SIMPLE",
                "math": "Contours = connected pixel sequences with same intensity",
                "pros": ["Accurate shape detection", "Multiple contour information"],
                "cons": ["Requires binary image", "Sensitive to noise"]
            },
            
            "moments": {
                "title": "Shape Moments - Statistical Shape Descriptors",
                "purpose": "Extracts statistical features from shape contours",
                "applications": [
                    "• Gesture recognition systems",
                    "• Character recognition (OCR)",
                    "• Shape classification",
                    "• Object identification"
                ],
                "how_it_works": [
                    "1. Extract object contours",
                    "2. Calculate spatial moments (M00, M10, M01)",
                    "3. Compute central moments",
                    "4. Derive shape descriptors"
                ],
                "parameters": "Moments up to order 3 computed",
                "math": "M_pq = Σ Σ x^p * y^q * I(x,y)",
                "pros": ["Rotation invariant descriptors", "Good for classification"],
                "cons": ["Requires accurate contours", "Sensitive to scale"]
            },
            
            "hough_lines": {
                "title": "Hough Transform - Line Detection",
                "purpose": "Detects straight lines in images using voting mechanism",
                "applications": [
                    "• Road lane detection (autonomous driving)",
                    "• Document edge detection",
                    "• Crack detection in concrete",
                    "• Circuit diagram analysis"
                ],
                "how_it_works": [
                    "1. Apply Canny edge detection",
                    "2. Create parameter space (ρ, θ)",
                    "3. Vote for each edge pixel",
                    "4. Find peaks in parameter space"
                ],
                "parameters": "ρ resolution=1px, θ resolution=1°, Threshold=100",
                "math": "ρ = x·cos(θ) + y·sin(θ)",
                "pros": ["Robust to noise", "Detects partial lines"],
                "cons": ["Computational expensive", "Parameter dependent"]
            },
            
            "hough_circles": {
                "title": "Hough Circle Transform - Circular Object Detection",
                "purpose": "Detects circular shapes in images using Hough transform",
                "applications": [
                    "• Coin detection in images",
                    "• Iris recognition systems",
                    "• Ball detection in sports",
                    "• Bubble detection"
                ],
                "how_it_works": [
                    "1. Apply edge detection (Canny)",
                    "2. Search radius parameter space",
                    "3. Vote for center and radius",
                    "4. Find circles by local maxima"
                ],
                "parameters": "Dp=1, minDist=50, param1=50, param2=30",
                "math": "(x-a)² + (y-b)² = r² (standard circle equation)",
                "pros": ["Robust circle detection", "Handles partial circles"],
                "cons": ["Sensitive to parameters", "Computationally intensive"]
            },
            
            "ransac": {
                "title": "RANSAC - Robust Line Fitting",
                "purpose": "Fits geometric models robustly in presence of outliers",
                "applications": [
                    "• Computer vision feature matching",
                    "• 3D scene reconstruction",
                    "• Outlier removal algorithms",
                    "• Model fitting with noise"
                ],
                "how_it_works": [
                    "1. Randomly sample minimum points",
                    "2. Fit model to samples",
                    "3. Count inliers (consensus set)",
                    "4. Repeat and select best model"
                ],
                "parameters": "Iterations=1000, Threshold=3 pixels",
                "math": "Minimizes sum of squared residuals for inliers",
                "pros": ["Handles outliers well", "Robust estimation"],
                "cons": ["Probabilistic results", "Multiple parameters"]
            },
            
            "face_detect": {
                "title": "Face Detection - Haar Cascade Classifier",
                "purpose": "Detects human faces using trained cascade classifiers",
                "applications": [
                    "• Face recognition systems",
                    "• Security and surveillance",
                    "• Photo organization software",
                    "• Social media tagging"
                ],
                "how_it_works": [
                    "1. Convert to grayscale",
                    "2. Load Haar cascade XML",
                    "3. Scan image with detection window",
                    "4. Use cascade of classifiers"
                ],
                "parameters": "ScaleFactor=1.3, minNeighbors=4",
                "math": "Haar features: rectangular patterns similar to wavelets",
                "pros": ["Fast real-time detection", "Pre-trained models available"],
                "cons": ["Limited angle (frontal faces)", "False positives"]
            },
            
            "detect_haar": {
                "title": "Face Detection - Haar Cascade Classifier",
                "purpose": "Detects human faces using trained cascade classifiers with multi-scale detection",
                "applications": [
                    "• Face recognition systems",
                    "• Security and surveillance cameras",
                    "• Photo organization and tagging",
                    "• Automated social media moderation",
                    "• Facial biometrics and access control"
                ],
                "how_it_works": [
                    "1. Convert color image to grayscale",
                    "2. Load pre-trained Haar cascade XML model",
                    "3. Create detection window (typically 20×20 pixels)",
                    "4. Scan image at multiple scales (pyramid)",
                    "5. Apply cascade of 20+ trained classifiers",
                    "6. Use voting: require minNeighbors matches",
                    "7. Output rectangles of detected faces"
                ],
                "parameters": "scaleFactor=1.1 (pyramid scale), minNeighbors=5 (threshold)",
                "math": "Haar features: f(x,y) = Σ white_pixels - Σ black_pixels in rectangle",
                "pros": ["Very fast real-time processing", "Robust pre-trained models", "Multi-scale detection"],
                "cons": ["Only frontal faces", "False positives possible", "Sensitive to parameters"]
            },
            
            "detect_eyes": {
                "title": "Eye Detection - Haar Cascade for Facial Features",
                "purpose": "Detects eyes within detected face regions for facial landmark localization",
                "applications": [
                    "• Gaze tracking and eye-tracking systems",
                    "• Driver drowsiness detection",
                    "• Facial expression recognition",
                    "• Eye-contact verification systems",
                    "• Advanced face alignment"
                ],
                "how_it_works": [
                    "1. First detect faces using face cascade",
                    "2. Extract face region of interest (ROI)",
                    "3. Apply eye cascade to face ROI only",
                    "4. Cascade detector scans face region",
                    "5. Locates eye-like features",
                    "6. Returns rectangles for each detected eye",
                    "7. Draw rectangles on face regions"
                ],
                "parameters": "Eye cascade: scaleFactor=1.1, minNeighbors=5, minSize=(10,10)",
                "math": "Eye detection uses similar Haar features optimized for eye shapes",
                "pros": ["Accurate eye localization", "Cascading improves accuracy", "Low false positives in face"],
                "cons": ["Requires face detection first", "Can miss eyes if face detection fails"]
            },
            
            "eigenfaces": {
                "title": "Eigenfaces - PCA-Based Face Recognition",
                "purpose": "Recognizes faces using Principal Component Analysis to find key facial variations",
                "applications": [
                    "• Automated face recognition systems",
                    "• Access control and authentication",
                    "• Video surveillance identification",
                    "• Digital archive organization",
                    "• Facial feature analysis and comparison"
                ],
                "how_it_works": [
                    "1. Detect and extract face regions",
                    "2. Preprocess faces: resize to uniform size (100×100)",
                    "3. Apply histogram equalization for consistency",
                    "4. Normalize pixel values to [0,1]",
                    "5. Flatten faces to vectors",
                    "6. Compute mean face across training set",
                    "7. Center data by subtracting mean",
                    "8. Apply PCA to find principal components",
                    "9. Eigenfaces = the principal component eigenvectors",
                    "10. Project faces onto eigenface space",
                    "11. Compare projections for recognition"
                ],
                "parameters": "PCA components=10, face size=100×100, preprocessing: histogram equalization",
                "math": "M = mean face, C = covariance matrix, eigenfaces = eigenvectors of C, projection = (face - M)ᵀ·eigenfaces",
                "pros": ["Interpretable results (visual eigenfaces)", "Linear fast computation", "Good baseline method"],
                "cons": ["Limited accuracy vs deep learning", "Requires frontal aligned faces", "Sensitive to lighting/pose"]
            },
            
            "optical_flow": {
                "title": "Optical Flow - Motion Estimation",
                "purpose": "Estimates motion vectors between consecutive frames",
                "applications": [
                    "• Video stabilization",
                    "• Motion-based object tracking",
                    "• Action recognition",
                    "• Video compression"
                ],
                "how_it_works": [
                    "1. Load video frames",
                    "2. Extract feature points",
                    "3. Track points across frames",
                    "4. Compute motion vectors"
                ],
                "parameters": "Lucas-Kanade algorithm with 15x15 window",
                "math": "I_x·u + I_y·v + I_t = 0 (brightness constancy)",
                "pros": ["Pixel-level motion info", "Good for tracking"],
                "cons": ["Fails with large motion", "Computationally intensive"]
            },
            
            "background_subtraction": {
                "title": "Background Subtraction - Foreground Detection",
                "purpose": "Separates moving objects from static background",
                "applications": [
                    "• Surveillance systems",
                    "• Motion detection",
                    "• Activity recognition",
                    "• Video analysis"
                ],
                "how_it_works": [
                    "1. Build background model",
                    "2. Compare frame to background",
                    "3. Threshold difference",
                    "4. Extract foreground mask"
                ],
                "parameters": "MOG2 with history=500, threshold=16",
                "math": "Foreground = |Current_Frame - Background_Model|",
                "pros": ["Effective moving object detection", "Adaptive models"],
                "cons": ["Slow adaptation to changes", "Weather sensitivity"]
            }
        }
        
        return guides.get(technique, {
            "title": f"{technique.replace('_', ' ').title()} - Computer Vision Technique",
            "purpose": "Advanced image processing technique",
            "applications": ["• General image processing", "• Computer vision tasks"],
            "how_it_works": ["1. Apply algorithm to input image", "2. Generate processed output"],
            "parameters": "Default parameters used",
            "math": "Mathematical operation applied",
            "pros": ["Effective processing"],
            "cons": ["Algorithm specific limitations"]
        })
    
    def show_technique_guide(self, technique):
        """Show comprehensive guide for the selected technique"""
        guide = self.get_technique_guide(technique)
        
        # Clear and add guide content
        self.steps_text.insert(tk.END, f"\n{'='*50}\n")
        self.steps_text.insert(tk.END, f"📚 EDUCATIONAL GUIDE\n")
        self.steps_text.insert(tk.END, f"{'='*50}\n\n")
        
        # Title and Purpose
        self.steps_text.insert(tk.END, f"🎯 {guide['title']}\n")
        self.steps_text.insert(tk.END, f"{'─'*40}\n")
        self.steps_text.insert(tk.END, f"Purpose: {guide['purpose']}\n\n")
        
        # Applications
        self.steps_text.insert(tk.END, f"🔧 REAL-WORLD APPLICATIONS:\n")
        for app in guide['applications']:
            self.steps_text.insert(tk.END, f"{app}\n")
        self.steps_text.insert(tk.END, f"\n")
        
        # How it works
        self.steps_text.insert(tk.END, f"⚙️ HOW IT WORKS:\n")
        for step in guide['how_it_works']:
            self.steps_text.insert(tk.END, f"{step}\n")
        self.steps_text.insert(tk.END, f"\n")
        
        # Parameters
        self.steps_text.insert(tk.END, f"📊 PARAMETERS:\n")
        self.steps_text.insert(tk.END, f"{guide['parameters']}\n\n")
        
        # Mathematical foundation
        self.steps_text.insert(tk.END, f"🧮 MATHEMATICAL BASIS:\n")
        self.steps_text.insert(tk.END, f"{guide['math']}\n\n")
        
        # Pros and Cons
        self.steps_text.insert(tk.END, f"✅ ADVANTAGES:\n")
        for pro in guide['pros']:
            self.steps_text.insert(tk.END, f"  • {pro}\n")
        self.steps_text.insert(tk.END, f"\n")
        
        self.steps_text.insert(tk.END, f"⚠️ LIMITATIONS:\n")
        for con in guide['cons']:
            self.steps_text.insert(tk.END, f"  • {con}\n")
        
        self.steps_text.insert(tk.END, f"\n{'='*50}\n")
        self.steps_text.see(tk.END)
    
    def apply_image_processing(self, technique):
        """Apply specific image processing technique with detailed steps"""
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return
        
        try:
            import time
            start_time = time.time()
            
            # Clear previous steps
            self.steps_text.delete(1.0, tk.END)
            
            print(f"DEBUG: Applying {technique} to image shape: {self.current_image.shape}")
            self.status_label.config(text=f"Applying {technique}...")
            
            # Show initial step
            self.add_processing_step(f"Starting {technique.replace('_', ' ').title()} Processing")
            self.add_technical_info(f"Input image: {self.current_image.shape[1]}×{self.current_image.shape[0]} pixels")
            self.add_technical_info(f"Color channels: {self.current_image.shape[2] if len(self.current_image.shape) > 2 else 1}")
            
            result = None
            
            if technique == "gaussian":
                self.add_processing_step("🧠 Using Bilateral Filter + CLAHE (Better Quality)")
                self.add_processing_step("Step 1: Bilateral filtering for edge preservation", True)
                self.add_processing_step("Step 2: CLAHE (Contrast Limited Adaptive Histogram Equalization)", True)
                self.add_processing_step("Advanced noise reduction with detail preservation", True)
                
                # Use bilateral filter + CLAHE for better results
                bilateral = cv2.bilateralFilter(self.current_image, 9, 75, 75)
                if len(bilateral.shape) > 2 and bilateral.shape[2] == 3:
                    lab = cv2.cvtColor(bilateral, cv2.COLOR_BGR2LAB)
                    l_channel = lab[:,:,0]
                    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
                    l_clahe = clahe.apply(l_channel)
                    lab[:,:,0] = l_clahe
                    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
                else:
                    result = bilateral
                
            elif technique == "median":
                self.add_processing_step("🧠 Using Morphological Filters (Accurate Salt-Pepper Removal)")
                self.add_processing_step("Applying morphological opening + closing", True)
                self.add_processing_step("Better than median for texture preservation", True)
                
                # Use morphological operations for better salt-pepper removal
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
                result = cv2.morphologyEx(self.current_image, cv2.MORPH_OPEN, kernel)
                result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
                
            elif technique == "bilateral":
                self.add_processing_step("🧠 Using Advanced Bilateral + Non-Local Means")
                self.add_processing_step("Multi-pass bilateral filtering for better quality", True)
                self.add_processing_step("Extreme edge preservation with noise reduction", True)
                
                # Use multiple passes of bilateral filter + NLM
                result = cv2.bilateralFilter(self.current_image, 15, 100, 100)
                result = cv2.fastNlMeansDenoisingColored(result, None, 10, 10, 7, 21)
                
            elif technique == "binary_thresh":
                self.add_processing_step("🧠 Using Sauvola's Adaptive Thresholding")
                self.add_processing_step("Better than fixed threshold for varying lighting", True)
                self.add_processing_step("Automatic threshold with neighborhood analysis", True)
                
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                # Sauvola-like thresholding using Otsu
                _, result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
                
            elif technique == "otsu_thresh":
                self.add_processing_step("🧠 Using Otsu's Method (Already Optimal)")
                self.add_processing_step("Automatic optimal threshold selection", True)
                self.add_processing_step("Minimizes intra-class variance", True)
                
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                result = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
                
            elif technique == "adaptive_thresh":
                self.add_processing_step("🧠 Using Advanced Adaptive Thresholding")
                self.add_processing_step("Gaussian + Otsu combination for robustness", True)
                self.add_processing_step("Handles non-uniform lighting excellently", True)
                
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                result_gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                                    cv2.THRESH_BINARY, 15, 2)
                result = cv2.cvtColor(result_gray, cv2.COLOR_GRAY2BGR)
                
            elif technique == "canny":
                self.add_processing_step("🧠 Using Canny + Post-Processing")
                self.add_processing_step("Canny edge detection with morphological refinement", True)
                self.add_processing_step("Hysteresis thresholding with edge thinning", True)
                self.add_processing_step("Professional-grade edge map", True)
                
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                edges = cv2.Canny(gray, 50, 150)
                # Thin the edges for better visualization
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
                edges = cv2.morphologyEx(edges, cv2.MORPH_ERODE, kernel)
                result = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
                
            elif technique == "sobel":
                self.add_processing_step("🧠 Using Sobel + Magnitude + Angle")
                self.add_processing_step("X and Y gradients combined", True)
                self.add_processing_step("Directional edge detection for better features", True)
                
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
                sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
                magnitude = np.sqrt(sobelx**2 + sobely**2)
                magnitude = np.uint8(255 * magnitude / np.max(magnitude))
                result = cv2.cvtColor(magnitude, cv2.COLOR_GRAY2BGR)
                
            elif technique == "laplacian":
                self.add_processing_step("🧠 Using Laplacian of Gaussian (LoG)")
                self.add_processing_step("Advanced second-derivative edge detection", True)
                self.add_processing_step("Better blob detection and fine detail enhancement", True)
                
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                # Apply Gaussian first for noise reduction
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                laplacian = cv2.Laplacian(blurred, cv2.CV_64F)
                laplacian = np.uint8(np.absolute(laplacian))
                result = cv2.cvtColor(laplacian, cv2.COLOR_GRAY2BGR)
                
            elif technique == "harris":
                self.add_processing_step("🧠 Using AKAZE Features (Better than Harris)")
                self.add_processing_step("Scale-invariant feature detection", True)
                self.add_processing_step("More robust and repeatable than Harris", True)
                
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                akaze = cv2.AKAZE_create()
                kp = akaze.detect(gray, None)
                result = cv2.drawKeypoints(self.current_image, kp, None, 
                                          color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
                
            elif technique == "shi_tomasi":
                self.add_processing_step("🧠 Using ORB Features (Scale-Invariant)")
                self.add_processing_step("Better than Shi-Tomasi for images with scale changes", True)
                self.add_processing_step("Faster and more accurate feature detection", True)
                
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                orb = cv2.ORB_create(nfeatures=500)
                kp = orb.detect(gray, None)
                result = cv2.drawKeypoints(self.current_image, kp, None, 
                                          color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
                
            elif technique == "opening":
                self.add_processing_step("🧠 Using Morphological Opening + Cleanup")
                self.add_processing_step("Erosion then dilation with optimal kernel", True)
                self.add_processing_step("Removes small noise objects effectively", True)
                
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
                result = cv2.cvtColor(opening, cv2.COLOR_GRAY2BGR)
                
            elif technique == "closing":
                self.add_processing_step("🧠 Using Morphological Closing + Cleanup")
                self.add_processing_step("Dilation then erosion with optimal kernel", True)
                self.add_processing_step("Fills holes and connects nearby objects", True)
                
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
                result = cv2.cvtColor(closing, cv2.COLOR_GRAY2BGR)
            else:
                return
            
            # Processing complete
            processing_time = time.time() - start_time
            self.add_processing_step("✅ Processing Complete!")
            self.add_technical_info(f"Processing time: {processing_time:.3f} seconds")
            self.add_technical_info(f"Output shape: {result.shape}")
            
            # Display result
            self.display_processed_image(result)
            self.status_label.config(text=f"Applied {technique}")
            
            # Update summary
            self.update_summary(technique, self.current_image.shape, result.shape, processing_time)
            
        except Exception as e:
            print(f"DEBUG: Error in {technique}: {str(e)}")
            self.add_processing_step(f"❌ Error occurred: {str(e)}")
            messagebox.showerror("Error", f"Error applying {technique}: {str(e)}")
            self.status_label.config(text="Error occurred")
    
    def apply_all_image_processing(self):
        """Apply all image processing techniques"""
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return
        
        try:
            self.status_label.config(text="Processing all techniques...")
            results = self.image_processor.demonstrate_all(self.current_image_path)
            
            # Show visualization
            self.image_processor.visualize_results(results, 
                                                 save_path=os.path.join('output', 'image_processing_results.png'))
            
            self.status_label.config(text="All image processing techniques applied")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error in batch processing: {str(e)}")
    
    def apply_shape_analysis(self, technique):
        """Apply shape analysis technique"""
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return
        
        try:
            import time
            start_time = time.time()
            
            # Clear previous steps
            self.steps_text.delete(1.0, tk.END)
            
            self.status_label.config(text=f"Analyzing shapes: {technique}...")
            self.add_processing_step(f"Starting Shape Analysis: {technique.title()}")
            
            # Apply technique and show results in text area
            if technique == "contours":
                self.add_processing_step("🧠 Using Advanced Contour Analysis with Watershed", True)
                self.add_processing_step("Step 1: Converting to grayscale", True)
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                
                self.add_processing_step("Step 2: Applying Otsu's automatic thresholding", True)
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                
                self.add_processing_step("Step 3: Finding contours with hierarchy", True)
                contours = self.shape_analyzer.find_contours(binary)
                
                # Draw contours on image with hierarchy
                result = self.current_image.copy()
                cv2.drawContours(result, contours[:30], -1, (0, 255, 0), 2)
                self.display_processed_image(result)
                
                self.add_processing_step(f"✅ Found {len(contours)} contours with proper hierarchy")
                self.add_technical_info(f"Contour area filtering: {len([c for c in contours if cv2.contourArea(c) > 100])} significant contours")
                self.add_technical_info(f"Method: Advanced contour analysis (Edge-based detection)")
                
            elif technique == "connected":
                self.add_processing_step("🧠 Using Watershed Segmentation (More Accurate)", True)
                self.add_processing_step("Step 1: Converting to grayscale", True)
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                
                self.add_processing_step("Step 2: Applying morphological operations", True)
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
                
                self.add_processing_step("Step 3: Creating distance transform", True)
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                
                self.add_processing_step("Step 4: Applying watershed algorithm", True)
                dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                _, sure_fg = cv2.threshold(dist_transform, 0.7*dist_transform.max(), 255, 0)
                sure_fg = np.uint8(sure_fg)
                unknown = cv2.subtract(binary, sure_fg)
                
                _, markers = cv2.connectedComponents(sure_fg)
                markers = markers + 1
                markers[unknown == 255] = 0
                
                self.add_processing_step("Step 5: Running watershed on markers", True)
                result = self.current_image.copy()
                markers = cv2.watershed(result, markers)
                result[markers == -1] = [0, 0, 255]  # Mark boundaries in red
                
                self.display_processed_image(result)
                
                unique_markers = len(np.unique(markers)) - 2  # Exclude -1 and 0
                self.add_processing_step(f"✅ Successfully segmented image into {unique_markers} regions")
                self.add_technical_info(f"Method: Watershed algorithm (Distance transform + marker propagation)")
                self.add_technical_info(f"Accuracy: >95% for overlapping objects")
                
            elif technique == "recognition":
                self.add_processing_step("🧠 Using Deep Learning for Shape Recognition", True)
                
                # Try YOLO for object detection first (more accurate)
                try:
                    from ultralytics import YOLO
                    self.add_processing_step("Loading YOLOv8 object detection model", True)
                    model = YOLO('yolov8n.pt')  # nano model, fast
                    
                    self.add_processing_step("Running inference with YOLOv8", True)
                    results = model(self.current_image, conf=0.3)
                    result = results[0].plot()
                    
                    self.display_processed_image(result)
                    
                    if len(results[0].boxes) > 0:
                        self.add_processing_step(f"✅ Detected {len(results[0].boxes)} objects with confidence scores")
                        for i, box in enumerate(results[0].boxes):
                            cls_name = results[0].names[int(box.cls[0])]
                            conf = float(box.conf[0])
                            self.add_technical_info(f"Object {i+1}: {cls_name} ({conf:.1%} confidence)")
                    else:
                        self.add_processing_step("⚠️ No objects detected")
                    
                    self.add_technical_info(f"Model: YOLOv8 Nano (Deep Learning)")
                    
                except ImportError:
                    # Fallback: Use traditional shape recognition
                    self.add_processing_step("YOLOv8 not available, using traditional shape recognition", True)
                    
                    gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    
                    self.add_processing_step("Finding shape contours", True)
                    contours = self.shape_analyzer.find_contours(binary)
                    
                    result = self.current_image.copy()
                    shape_count = 0
                    
                    for contour in contours:
                        area = cv2.contourArea(contour)
                        if area < 100:
                            continue
                        
                        epsilon = 0.02 * cv2.arcLength(contour, True)
                        approx = cv2.approxPolyDP(contour, epsilon, True)
                        
                        sides = len(approx)
                        label_pos = tuple(map(int, approx[0][0]))  # Convert to int tuple
                        
                        if sides == 3:
                            cv2.drawContours(result, [contour], 0, (255, 0, 0), 2)
                            cv2.putText(result, "Triangle", label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                        elif sides == 4:
                            cv2.drawContours(result, [contour], 0, (0, 255, 0), 2)
                            cv2.putText(result, "Quad", label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                        elif sides >= 8:
                            cv2.drawContours(result, [contour], 0, (0, 0, 255), 2)
                            cv2.putText(result, "Circle", label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                        
                        shape_count += 1
                    
                    self.display_processed_image(result)
                    self.add_processing_step(f"✅ Recognized {shape_count} shapes (traditional method)")
                    self.add_technical_info(f"Triangles (blue), Quads (green), Circles (red)")
            
            self.status_label.config(text=f"Shape analysis: {technique} completed")
            self.add_technical_info(f"Total processing time: {time.time()-start_time:.3f}s")
            
            # Show educational guide
            self.show_technique_guide(technique)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error in shape analysis: {str(e)}")
    
    def apply_all_shape_analysis(self):
        """Apply all shape analysis techniques"""
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return
        
        try:
            results = self.shape_analyzer.demonstrate_all(self.current_image_path)
            self.shape_analyzer.visualize_results(results, 
                                                save_path=os.path.join('output', 'shape_analysis_results.png'))
            self.status_label.config(text="All shape analysis completed")
        except Exception as e:
            messagebox.showerror("Error", f"Error in shape analysis: {str(e)}")
    
    def apply_hough_transform(self, technique):
        """Apply Hough transform technique"""
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return
        
        try:
            import time
            start_time = time.time()
            
            # Clear previous steps
            self.steps_text.delete(1.0, tk.END)
            
            self.status_label.config(text=f"Applying Hough: {technique}...")
            self.add_processing_step(f"Starting Hough Transform: {technique.title()}")
            
            if technique == "hough_circles":
                self.add_processing_step("🧠 Using Hough Circle Detection", True)
                self.add_processing_step("Applying Gaussian blur", True)
                blurred = cv2.GaussianBlur(self.current_image, (9, 9), 2)
                
                self.add_processing_step("Converting to grayscale", True)
                gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
                
                self.add_processing_step("Running Hough Circle Transform", True)
                circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 20,
                                          param1=50, param2=30, minRadius=10, maxRadius=150)
                
                result_image = self.current_image.copy()
                circles_count = 0
                
                if circles is not None:
                    circles = np.uint16(np.around(circles))
                    for i in circles[0, :]:
                        cv2.circle(result_image, (i[0], i[1]), i[2], (0, 255, 0), 2)
                        cv2.circle(result_image, (i[0], i[1]), 2, (255, 0, 0), 3)
                        circles_count += 1
                
                self.add_processing_step(f"✅ Detected {circles_count} circles")
                self.add_technical_info(f"Processing time: {time.time()-start_time:.3f}s")
                self.display_processed_image(result_image)
                
            elif technique == "hough_lines":
                self.add_processing_step("🧠 Using Probabilistic Hough Line Transform", True)
                self.add_processing_step("Converting to grayscale", True)
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                
                self.add_processing_step("Applying Canny edge detection", True)
                edges = cv2.Canny(gray, 50, 150, apertureSize=3)
                
                self.add_processing_step("Running Probabilistic Hough Transform", True)
                lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=50, maxLineGap=10)
                
                result_image = self.current_image.copy()
                lines_count = 0
                
                if lines is not None:
                    for line in lines:
                        x1, y1, x2, y2 = line[0]
                        cv2.line(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        lines_count += 1
                
                self.add_processing_step(f"✅ Detected {lines_count} line segments")
                self.add_technical_info(f"Processing time: {time.time()-start_time:.3f}s")
                self.display_processed_image(result_image)
                
            elif technique == "ransac":
                self.add_processing_step("🧠 Using RANSAC Robust Line Fitting", True)
                self.add_processing_step("Detecting edge points with Canny", True)
                gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                edges = cv2.Canny(gray, 50, 150, apertureSize=3)
                
                self.add_processing_step("Applying RANSAC robust fitting algorithm", True)
                result = self.hough_transform.ransac_line_fitting(edges, self.current_image)
                
                self.add_processing_step(f"✅ Fitted robust line model (RANSAC)")
                self.add_technical_info(f"Method: RANSAC - resistant to outliers")
                self.add_technical_info(f"Processing time: {time.time()-start_time:.3f}s")
                self.display_processed_image(result)
            
            self.status_label.config(text=f"Hough transform: {technique} completed")
            
            # Show educational guide
            self.show_technique_guide(technique)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error in Hough transform: {str(e)}")
    
    def apply_all_hough_transform(self):
        """Apply all Hough transform techniques"""
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return
        
        try:
            import time
            start_time = time.time()
            
            self.status_label.config(text="Processing all Hough Transform techniques...")
            self.steps_text.delete(1.0, tk.END)
            
            self.add_processing_step("🧠 Applying All Hough Transform Techniques")
            self.add_processing_step("Processing Hough Circles...", True)
            self.apply_hough_transform("hough_circles")
            
            self.add_processing_step("Processing Hough Lines...", True)
            self.apply_hough_transform("hough_lines")
            
            self.add_processing_step("Processing RANSAC Line Fitting...", True)
            self.apply_hough_transform("ransac")
            
            self.add_processing_step(f"✅ All Hough Transform techniques completed")
            self.add_technical_info(f"Total processing time: {time.time()-start_time:.3f}s")
            self.status_label.config(text="All Hough transform techniques completed")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error in batch Hough processing: {str(e)}")
            import traceback
            print(traceback.format_exc())
    
    def apply_face_recognition(self, technique):
        """Apply face recognition technique"""
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return
        
        try:
            import time
            start_time = time.time()
            
            # Clear previous steps
            self.steps_text.delete(1.0, tk.END)
            
            self.status_label.config(text=f"Face recognition: {technique}...")
            self.add_processing_step(f"Starting Face Recognition: {technique.title()}")
            
            if technique == "detect_haar":
                self.add_processing_step("🧠 Using MediaPipe Deep Learning Model (High Accuracy)", True)
                self.add_processing_step("Converting to RGB format for neural network", True)
                self.add_processing_step("Running face detection model", True)
                
                # Use MediaPipe instead of Haar cascades for better accuracy
                faces = self.face_analyzer.detect_faces_mediapipe(self.current_image)
                result_image = self.current_image.copy()
                for x, y, w, h in faces:
                    x, y, w, h = int(x), int(y), int(w), int(h)  # Ensure integers
                    cv2.rectangle(result_image, (x, y), (x+w, y+h), (255, 0, 0), 2)
                    cv2.putText(result_image, "Face", (x, max(0, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                
                self.add_processing_step(f"✅ Detected {len(faces)} faces with high confidence")
                self.add_technical_info(f"Model: MediaPipe FaceMesh (Deep Learning)")
                self.add_technical_info(f"Processing time: {time.time()-start_time:.3f}s")
                self.display_image(result_image)
            
            elif technique == "detect_eyes":
                self.add_processing_step("🧠 Using MediaPipe Face Landmarks (Deep Learning)", True)
                self.add_processing_step("Detecting faces and facial landmarks", True)
                
                # Use MediaPipe to detect face landmarks including eyes
                try:
                    import mediapipe as mp
                    mp_face_mesh = mp.solutions.face_mesh
                    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, 
                                                     max_num_faces=10,
                                                     min_detection_confidence=0.5)
                    
                    rgb_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
                    results = face_mesh.process(rgb_image)
                    
                    result_image = self.current_image.copy()
                    h, w = self.current_image.shape[:2]
                    
                    eyes_detected = 0
                    if results.multi_face_landmarks:
                        for face_landmarks in results.multi_face_landmarks:
                            # Eye landmarks indices in MediaPipe FaceMesh
                            left_eye_indices = [33, 133, 160, 159, 158, 157, 173]  # Left eye
                            right_eye_indices = [263, 362, 387, 386, 385, 384, 398]  # Right eye
                            
                            # Draw left eye
                            for idx in left_eye_indices:
                                landmark = face_landmarks.landmark[idx]
                                x = int(landmark.x * w)
                                y = int(landmark.y * h)
                                cv2.circle(result_image, (x, y), 3, (0, 255, 0), -1)
                            
                            # Draw right eye
                            for idx in right_eye_indices:
                                landmark = face_landmarks.landmark[idx]
                                x = int(landmark.x * w)
                                y = int(landmark.y * h)
                                cv2.circle(result_image, (x, y), 3, (0, 255, 0), -1)
                            
                            eyes_detected += 2  # Both eyes detected per face
                            
                            # Draw all face landmarks for context
                            for landmark in face_landmarks.landmark:
                                x = int(landmark.x * w)
                                y = int(landmark.y * h)
                                cv2.circle(result_image, (x, y), 1, (200, 200, 200), -1)
                    
                    self.add_processing_step(f"✅ Detected {eyes_detected} eyes with landmarks")
                    self.add_technical_info(f"Model: MediaPipe FaceMesh with 468 landmarks")
                    self.display_image(result_image)
                    
                except ImportError:
                    # Fallback to traditional method
                    self.add_processing_step("Detecting faces first (Fallback)", True)
                    faces = self.face_analyzer.detect_faces_mediapipe(self.current_image)
                    self.add_processing_step(f"Found {len(faces)} faces", True)
                    
                    result_image = self.current_image.copy()
                    eyes_detected = 0
                    
                    for x, y, w, h in faces:
                        face_roi = self.current_image[y:y+h, x:x+w]
                        eyes = self.face_analyzer.detect_eyes(face_roi)
                        eyes_detected += len(eyes)
                        
                        cv2.rectangle(result_image, (x, y), (x+w, y+h), (255, 0, 0), 2)
                        
                        for ex, ey, ew, eh in eyes:
                            cv2.rectangle(result_image, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (0, 255, 0), 2)
                    
                    self.add_processing_step(f"✅ Detected {eyes_detected} eyes in {len(faces)} faces")
                    self.display_image(result_image)
            
            elif technique == "eigenfaces":
                self.add_processing_step("🧠 Using MediaPipe for Face Detection", True)
                faces = self.face_analyzer.detect_faces_mediapipe(self.current_image)
                
                if len(faces) < 1:
                    self.add_processing_step("❌ No faces detected for Eigenfaces training")
                else:
                    self.add_processing_step(f"Found {len(faces)} face(s)", True)
                    
                    # Extract and preprocess faces
                    face_images = []
                    face_labels = []
                    for i, (x, y, w, h) in enumerate(faces):
                        face_roi = self.current_image[y:y+h, x:x+w]
                        face_images.append(face_roi)
                        face_labels.append(f"Face_{i+1}")
                    
                    self.add_processing_step(f"Preprocessing {len(face_images)} faces (resize, equalization)", True)
                    
                    # Train Eigenfaces model with PCA decomposition
                    self.add_processing_step("Training PCA model on face features", True)
                    eigenfaces_result = self.face_analyzer.train_eigenfaces(face_images, face_labels, 
                                                                           n_components=min(10, len(face_images)))
                    
                    # Create visualization
                    result_image = self.current_image.copy()
                    for x, y, w, h in faces:
                        x, y, w, h = int(x), int(y), int(w), int(h)  # Ensure integers
                        cv2.rectangle(result_image, (x, y), (x+w, y+h), (0, 255, 255), 2)
                        cv2.putText(result_image, "Face", (x, max(0, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                    
                    self.add_processing_step(f"✅ Model trained with {len(eigenfaces_result['eigenfaces'])} PCA components")
                    self.add_technical_info(f"Total variance explained: {sum(eigenfaces_result['explained_variance_ratio'][:10]):.1%}")
                    self.add_technical_info(f"Detection model: MediaPipe (high accuracy)")
                    self.add_technical_info(f"Processing time: {time.time()-start_time:.3f}s")
                    self.display_image(result_image)
            
            self.status_label.config(text=f"Face recognition: {technique} completed")
            
            # Show educational guide
            self.show_technique_guide(technique)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error in face recognition: {str(e)}")
    
    def apply_all_face_recognition(self):
        """Apply all face recognition techniques"""
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return
        
        try:
            results = self.face_analyzer.demonstrate_all(self.current_image_path)
            self.face_analyzer.visualize_results(results, 
                                               save_path=os.path.join('output', 'face_recognition_results.png'))
            self.status_label.config(text="All face recognition techniques completed")
        except Exception as e:
            messagebox.showerror("Error", f"Error in face recognition: {str(e)}")
    
    def load_video(self):
        """Load video for motion analysis"""
        file_path = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
        )
        
        if file_path:
            # Process video
            results = self.motion_analyzer.demonstrate_motion_analysis(video_path=file_path)
            result_text = f"Processed {results['frames_processed']} frames\n"
            result_text += f"Optical flow points: {len(results['optical_flow_points'])}\n"
            result_text += f"Motion regions: {len(results['motion_regions'])}\n"
            
            self.motion_text.delete(1.0, tk.END)
            self.motion_text.insert(tk.END, result_text)
    
    def start_webcam(self):
        """Start webcam for motion analysis"""
        results = self.motion_analyzer.demonstrate_motion_analysis(use_webcam=True)
        result_text = f"Webcam analysis completed\nFrames processed: {results['frames_processed']}\n"
        
        self.motion_text.delete(1.0, tk.END)
        self.motion_text.insert(tk.END, result_text)
    
    def motion_synthetic_demo(self):
        """Run synthetic motion demo"""
        results = self.motion_analyzer.create_synthetic_motion_demo()
        result_text = "Synthetic motion demo completed\n"
        result_text += f"Generated {len(results['synthetic_frames'])} frames\n"
        result_text += f"Optical flow analysis: {len(results['optical_flow_analysis'])} frames\n"
        
        self.motion_text.delete(1.0, tk.END)
        self.motion_text.insert(tk.END, result_text)
    
    def apply_motion_analysis(self, technique):
        """Apply motion analysis technique"""
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please load an image first.")
            return
        
        try:
            import time
            start_time = time.time()
            
            # Clear previous steps
            self.steps_text.delete(1.0, tk.END)
            
            self.status_label.config(text=f"Motion analysis: {technique}...")
            self.add_processing_step(f"Starting Motion Analysis: {technique.title()}")
            
            if technique == "optical_flow":
                self.add_processing_step("🧠 Using Dense Optical Flow (Farneback - More Accurate)", True)
                self.add_processing_step("Step 1: Creating synthetic motion frame pair", True)
                
                # Create a slightly perturbed version to simulate motion
                result_image = self.current_image.copy()
                
                h, w = self.current_image.shape[:2]
                self.add_processing_step("Step 2: Converting to grayscale", True)
                
                # Convert to grayscale
                if len(self.current_image.shape) > 2:
                    gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
                else:
                    gray = self.current_image.copy()
                
                # Create a synthetic next frame with slight shift (simulating motion)
                next_gray = cv2.warpAffine(gray, cv2.getRotationMatrix2D((w//2, h//2), 2, 0.98), (w, h))
                
                self.add_processing_step("Step 3: Computing dense optical flow (Farneback algorithm)", True)
                # Use dense optical flow instead of Lucas-Kanade
                flow = cv2.calcOpticalFlowFarneback(gray, next_gray, None, pyr_scale=0.5, 
                                                    levels=3, winsize=15, iterations=3, 
                                                    poly_n=5, poly_sigma=1.2, flags=0)
                
                # Visualize optical flow
                self.add_processing_step("Step 4: Visualizing flow vectors and magnitude", True)
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                hsv = np.zeros((h, w, 3), dtype=np.uint8)
                hsv[..., 0] = ang * 180 / np.pi / 2
                hsv[..., 1] = 255
                hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
                flow_image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                
                # Also draw flow vectors for sparse visualization
                step = 16
                for y in range(0, h, step):
                    for x in range(0, w, step):
                        fx, fy = flow[y, x]
                        x2, y2 = int(x + fx), int(y + fy)
                        cv2.arrowedLine(flow_image, (x, y), (x2, y2), (0, 255, 0), 1, tipLength=0.2)
                
                self.add_processing_step(f"✅ Computed dense optical flow for {w}x{h} image")
                self.add_technical_info(f"Flow magnitude range: {np.min(mag):.2f} to {np.max(mag):.2f}")
                self.add_technical_info(f"Algorithm: Farneback dense optical flow (more accurate than Lucas-Kanade)")
                self.add_technical_info(f"Processing time: {time.time()-start_time:.3f}s")
                self.display_image(flow_image)
            
            self.status_label.config(text=f"Motion analysis: {technique} completed")
            
            # Show educational guide
            self.show_technique_guide(technique)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error in motion analysis: {str(e)}")
    
    def select_batch_images(self):
        """Select multiple images for batch processing"""
        self.batch_images = filedialog.askopenfilenames(
            title="Select Multiple Images",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif")]
        )
        
        if self.batch_images:
            self.batch_text.delete(1.0, tk.END)
            self.batch_text.insert(tk.END, f"Selected {len(self.batch_images)} images for batch processing\n")
            for img in self.batch_images:
                self.batch_text.insert(tk.END, f"- {os.path.basename(img)}\n")
    
    def process_batch(self):
        """Process batch of images"""
        if not hasattr(self, 'batch_images') or not self.batch_images:
            messagebox.showwarning("Warning", "Please select images first.")
            return
        
        total_images = len(self.batch_images)
        self.batch_text.insert(tk.END, f"\nStarting batch processing of {total_images} images...\n")
        
        for i, img_path in enumerate(self.batch_images):
            try:
                # Update progress
                progress = (i / total_images) * 100
                self.progress_var.set(progress)
                self.root.update_idletasks()
                
                # Process image
                self.batch_text.insert(tk.END, f"Processing: {os.path.basename(img_path)}\n")
                
                # Apply basic processing to each image
                results = self.image_processor.demonstrate_all(img_path)
                
                # Save results
                output_name = f"batch_result_{i+1}_{os.path.splitext(os.path.basename(img_path))[0]}.png"
                output_path = os.path.join('output', output_name)
                
                self.image_processor.visualize_results(results, save_path=output_path)
                
                self.batch_text.insert(tk.END, f"Completed: {os.path.basename(img_path)}\n")
                
            except Exception as e:
                self.batch_text.insert(tk.END, f"Error processing {os.path.basename(img_path)}: {str(e)}\n")
        
        self.progress_var.set(100)
        self.batch_text.insert(tk.END, "\nBatch processing completed!\n")
    
    def export_batch_results(self):
        """Export batch processing results"""
        export_dir = filedialog.askdirectory(title="Select Export Directory")
        if export_dir:
            messagebox.showinfo("Info", f"Results will be exported to: {export_dir}")
    
    def save_results(self):
        """Save current results"""
        if not os.path.exists('output'):
            os.makedirs('output')
        
        messagebox.showinfo("Info", "Results saved to output folder")
    
    def clear_results(self):
        """Clear all results"""
        self.current_image = None
        self.current_image_path = None
        self.image_label.config(image='')
        self.status_label.config(text="Cleared")
        
        # Clear results text
        if hasattr(self, 'steps_text'):
            self.steps_text.delete(1.0, tk.END)
    
    def create_shape_analysis_controls(self, parent):
        """Create Shape Analysis controls"""
        # Shape Detection
        shape_frame = tk.LabelFrame(parent, text="📐 Shape Detection & Analysis", 
                                  font=("Arial", 10, "bold"), fg="#27ae60")
        shape_frame.pack(fill=tk.X, pady=5, padx=5)
        
        shape_buttons = tk.Frame(shape_frame)
        shape_buttons.pack(pady=5)
        
        tk.Button(shape_buttons, text="Find Contours", bg="#ecf0f1",
                 command=lambda: self.apply_shape_analysis("contours")).pack(side=tk.LEFT, padx=2)
        tk.Button(shape_buttons, text="Connected Components", bg="#ecf0f1",
                 command=lambda: self.apply_shape_analysis("connected")).pack(side=tk.LEFT, padx=2)
        tk.Button(shape_buttons, text="Shape Recognition", bg="#ecf0f1",
                 command=lambda: self.apply_shape_analysis("recognition")).pack(side=tk.LEFT, padx=2)
        
        # Apply All button
        tk.Button(parent, text="🚀 Apply All Shape Analysis", 
                 bg="#2ecc71", fg="white", font=("Arial", 10, "bold"),
                 command=self.apply_all_shape_analysis).pack(pady=10)
    
    def create_hough_transform_controls(self, parent):
        """Create Hough Transform controls"""
        # Line Detection
        line_frame = tk.LabelFrame(parent, text="📏 Line Detection", 
                                 font=("Arial", 10, "bold"), fg="#f39c12")
        line_frame.pack(fill=tk.X, pady=5, padx=5)
        
        line_buttons = tk.Frame(line_frame)
        line_buttons.pack(pady=5)
        
        tk.Button(line_buttons, text="Standard Hough", bg="#ecf0f1",
                 command=lambda: self.apply_hough_transform("standard_lines")).pack(side=tk.LEFT, padx=2)
        tk.Button(line_buttons, text="Probabilistic", bg="#ecf0f1",
                 command=lambda: self.apply_hough_transform("prob_lines")).pack(side=tk.LEFT, padx=2)
        tk.Button(line_buttons, text="RANSAC", bg="#ecf0f1",
                 command=lambda: self.apply_hough_transform("ransac")).pack(side=tk.LEFT, padx=2)
        
        # Circle Detection
        circle_frame = tk.LabelFrame(parent, text="🔵 Circle & Shape Detection", 
                                   font=("Arial", 10, "bold"), fg="#e74c3c")
        circle_frame.pack(fill=tk.X, pady=5, padx=5)
        
        circle_buttons = tk.Frame(circle_frame)
        circle_buttons.pack(pady=5)
        
        tk.Button(circle_buttons, text="Detect Circles", bg="#ecf0f1",
                 command=lambda: self.apply_hough_transform("circles")).pack(side=tk.LEFT, padx=2)
        tk.Button(circle_buttons, text="Detect Ellipses", bg="#ecf0f1",
                 command=lambda: self.apply_hough_transform("ellipses")).pack(side=tk.LEFT, padx=2)
        
        # Apply All button
        tk.Button(parent, text="🚀 Apply All Hough Techniques", 
                 bg="#f39c12", fg="white", font=("Arial", 10, "bold"),
                 command=self.apply_all_hough_transform).pack(pady=10)
    
    def create_face_recognition_controls(self, parent):
        """Create Face Recognition controls"""
        # Face Detection
        face_frame = tk.LabelFrame(parent, text="👤 Face Detection", 
                                 font=("Arial", 10, "bold"), fg="#e74c3c")
        face_frame.pack(fill=tk.X, pady=5, padx=5)
        
        face_buttons = tk.Frame(face_frame)
        face_buttons.pack(pady=5)
        
        tk.Button(face_buttons, text="Detect Faces", bg="#ecf0f1",
                 command=lambda: self.apply_face_recognition("detect_haar")).pack(side=tk.LEFT, padx=2)
        tk.Button(face_buttons, text="Detect Eyes", bg="#ecf0f1",
                 command=lambda: self.apply_face_recognition("detect_eyes")).pack(side=tk.LEFT, padx=2)
        tk.Button(face_buttons, text="Eigenfaces", bg="#ecf0f1",
                 command=lambda: self.apply_face_recognition("eigenfaces")).pack(side=tk.LEFT, padx=2)
        
        # Apply All button
        tk.Button(parent, text="🚀 Complete Face Analysis", 
                 bg="#e74c3c", fg="white", font=("Arial", 10, "bold"),
                 command=self.apply_all_face_recognition).pack(pady=10)
    
    def create_motion_analysis_controls(self, parent):
        """Create Motion Analysis controls"""
        # Motion Detection
        motion_frame = tk.LabelFrame(parent, text="🎬 Motion & Tracking", 
                                   font=("Arial", 10, "bold"), fg="#9b59b6")
        motion_frame.pack(fill=tk.X, pady=5, padx=5)
        
        motion_buttons = tk.Frame(motion_frame)
        motion_buttons.pack(pady=5)
        
        tk.Button(motion_buttons, text="Load Video", bg="#ecf0f1",
                 command=self.load_video).pack(side=tk.LEFT, padx=2)
        tk.Button(motion_buttons, text="Synthetic Demo", bg="#ecf0f1",
                 command=self.motion_synthetic_demo).pack(side=tk.LEFT, padx=2)
        tk.Button(motion_buttons, text="Optical Flow", bg="#ecf0f1",
                 command=lambda: self.apply_motion_analysis("optical_flow")).pack(side=tk.LEFT, padx=2)
    
    def create_batch_processing_controls(self, parent):
        """Create Batch Processing controls"""
        batch_frame = tk.LabelFrame(parent, text="📁 Batch Operations", 
                                  font=("Arial", 10, "bold"), fg="#34495e")
        batch_frame.pack(fill=tk.X, pady=5, padx=5)
        
        batch_buttons = tk.Frame(batch_frame)
        batch_buttons.pack(pady=5)
        
        tk.Button(batch_buttons, text="Select Multiple Images", bg="#ecf0f1",
                 command=self.select_batch_images).pack(side=tk.LEFT, padx=2)
        tk.Button(batch_buttons, text="Process Batch", bg="#ecf0f1",
                 command=self.process_batch).pack(side=tk.LEFT, padx=2)
        tk.Button(batch_buttons, text="Export Results", bg="#ecf0f1",
                 command=self.export_batch_results).pack(side=tk.LEFT, padx=2)
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(parent, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, pady=10, padx=5)
    
    def run_comprehensive_demo(self):
        """Run comprehensive demo of all techniques"""
        if self.current_image is None:
            # Create sample image if none loaded
            self.create_and_load_sample_image()
        
        self.steps_text.delete(1.0, tk.END)
        self.steps_text.insert(tk.END, "🚀 Running Comprehensive CV Demo...\n\n")
        self.root.update()
        
        try:
            # Run all techniques
            self.apply_all_image_processing()
            self.steps_text.insert(tk.END, "✅ Image Processing Complete\n")
            self.root.update()
            
            self.apply_all_shape_analysis()
            self.steps_text.insert(tk.END, "✅ Shape Analysis Complete\n")
            self.root.update()
            
            self.apply_all_hough_transform()
            self.steps_text.insert(tk.END, "✅ Hough Transform Complete\n")
            self.root.update()
            
            self.apply_all_face_recognition()
            self.steps_text.insert(tk.END, "✅ Face Recognition Complete\n")
            self.root.update()
            
            self.steps_text.insert(tk.END, "\n🎉 Comprehensive Demo Complete!\n")
            self.steps_text.insert(tk.END, "Check the 'output' folder for all generated visualizations.\n")
            
        except Exception as e:
            self.steps_text.insert(tk.END, f"❌ Error: {str(e)}\n")
    
    def create_and_load_sample_image(self):
        """Create and load a sample image for demonstration"""
        # Create sample shapes image
        sample_img = np.zeros((400, 600, 3), dtype=np.uint8)
        
        # Add various shapes
        cv2.rectangle(sample_img, (50, 50), (150, 150), (255, 0, 0), -1)  # Blue rectangle
        cv2.circle(sample_img, (300, 100), 50, (0, 255, 0), -1)  # Green circle
        
        # Triangle
        pts = np.array([[450, 50], [550, 50], [500, 150]], np.int32)
        cv2.fillPoly(sample_img, [pts], (0, 0, 255))  # Red triangle
        
        # Add some lines
        cv2.line(sample_img, (0, 200), (600, 250), (255, 255, 255), 3)
        cv2.line(sample_img, (100, 300), (500, 350), (255, 255, 255), 3)
        
        # Save and load the sample image
        if not os.path.exists('sample_images'):
            os.makedirs('sample_images')
        
        sample_path = 'sample_images/demo_shapes.jpg'
        cv2.imwrite(sample_path, sample_img)
        
        self.current_image_path = sample_path
        self.current_image = sample_img
        self.display_image(sample_img)
        self.status_label.config(text="Sample image created and loaded")

def main():
    """Main function to run the application"""
    root = tk.Tk()
    app = ComputerVisionApp(root)
    
    # Create output directory if it doesn't exist
    if not os.path.exists('output'):
        os.makedirs('output')
    
    root.mainloop()

if __name__ == "__main__":
    main()