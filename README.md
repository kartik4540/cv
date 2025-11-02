# Computer Vision Project - Comprehensive CV Techniques

## Overview

This project implements a comprehensive computer vision system covering multiple units from classical image processing to advanced applications. The project includes **6+ major CV functionalities** from your curriculum, demonstrating techniques from all 5 units.

## Features Implemented

### 🖼️ Unit 1 - Image Processing Foundations
- **Classical Filtering Operations**: Gaussian, Median, Bilateral filters
- **Thresholding Techniques**: Binary, Otsu, Adaptive thresholding
- **Edge Detection**: Canny, Sobel, Laplacian, Scharr edge detection
- **Corner Detection**: Harris corners, Shi-Tomasi, SIFT, ORB
- **Mathematical Morphology**: Erosion, Dilation, Opening, Closing, Gradient
- **Texture Analysis**: Local Binary Patterns (LBP), Gray Level Co-occurrence Matrix (GLCM)

### 📐 Unit 2 - Shapes and Regions
- **Binary Shape Analysis**: Connected components, object labeling and counting
- **Size Filtering**: Remove small/large objects based on area
- **Distance Functions**: Euclidean, Manhattan, Chessboard distance transforms
- **Skeletons and Thinning**: Morphological skeleton, Zhang-Suen thinning
- **Boundary Tracking**: Contour detection and simplification
- **Shape Recognition**: Basic geometric shape classification
- **Moment Calculation**: Regular moments, Hu invariant moments
- **Boundary Descriptors**: Chain codes, Fourier descriptors
- **Centroidal Profiles**: Distance from centroid to boundary
- **Occlusion Handling**: Basic morphological approaches

### 📏 Unit 3 - Hough Transform
- **Line Detection**: Standard and Probabilistic Hough Transform
- **Foot-of-Normal Method**: Alternative line parameterization
- **Line Fitting**: Least squares and RANSAC methods
- **Circle Detection**: Hough Circle Transform with center refinement
- **Ellipse Detection**: Contour-based ellipse fitting
- **Hole Detection**: Circular void detection
- **Case Study**: Human iris location using Hough circles
- **Generalized Hough Transform**: Template matching approach

### 👤 Unit 4 & 5 - Vision, Motion & Applications
- **Face Detection**: Haar cascades, eye and smile detection
- **Face Recognition**: Eigenfaces implementation
- **Face Alignment**: Eye-based geometric alignment
- **Active Appearance Models**: Simplified statistical shape/appearance models
- **Optical Flow**: Lucas-Kanade and Farneback dense flow
- **Background Subtraction**: MOG2, KNN, frame difference methods
- **Object Tracking**: CSRT, KCF, MOSSE, MIL trackers
- **Motion Detection**: Frame-based motion region detection
- **Particle Filters**: Probabilistic tracking approach
- **Chamfer Matching**: Shape-based template matching

## Project Structure

```
computer_vision_project/
├── main.py                    # Main GUI application
├── requirements.txt           # Python dependencies
├── modules/                   # CV implementation modules
│   ├── image_processing.py    # Unit 1: Image processing foundations
│   ├── shape_analysis.py      # Unit 2: Shape and region analysis
│   ├── hough_transform.py     # Unit 3: Hough transform techniques
│   ├── face_recognition.py    # Unit 5: Face detection/recognition
│   └── motion_analysis.py     # Unit 4: Vision and motion
├── sample_images/             # Test images for demonstrations
├── output/                    # Generated results and visualizations
└── README.md                  # This documentation
```

## Installation & Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Additional Requirements (if needed)

```bash
# For face recognition (if not included in opencv-python)
pip install opencv-contrib-python==4.8.1.78

# For enhanced scientific computing
pip install scikit-learn==1.3.0
```

### 3. Run the Application

```bash
python main.py
```

## Usage Guide

### GUI Application

The main application provides a comprehensive GUI with the following tabs:

1. **Image Processing Tab**
   - Load images and apply various filters
   - Test thresholding and edge detection
   - Perform morphological operations
   - Analyze texture patterns

2. **Shape Analysis Tab**
   - Detect and analyze object shapes
   - Calculate moments and descriptors
   - Perform shape recognition
   - Handle connected components

3. **Hough Transform Tab**
   - Detect lines, circles, and ellipses
   - Apply RANSAC for robust fitting
   - Perform generalized shape detection

4. **Face Recognition Tab**
   - Detect faces using multiple methods
   - Train and test Eigenfaces
   - Perform face alignment
   - Eye and smile detection

5. **Motion Analysis Tab**
   - Analyze video sequences
   - Track objects across frames
   - Detect motion patterns
   - Background subtraction

6. **Batch Processing Tab**
   - Process multiple images
   - Export comprehensive results
   - Progress tracking

### Command Line Usage

You can also use individual modules programmatically:

```python
from modules.image_processing import ImageProcessor
from modules.shape_analysis import ShapeAnalyzer
from modules.hough_transform import HoughTransform
from modules.face_recognition import FaceAnalyzer
from modules.motion_analysis import MotionAnalyzer

# Example: Image processing
processor = ImageProcessor()
results = processor.demonstrate_all('path/to/image.jpg')
processor.visualize_results(results, 'output/results.png')

# Example: Shape analysis
analyzer = ShapeAnalyzer()
shape_results = analyzer.demonstrate_all('path/to/image.jpg')
analyzer.visualize_results(shape_results)

# Example: Hough transforms
hough = HoughTransform()
hough_results = hough.demonstrate_all('path/to/image.jpg')
hough.visualize_results(hough_results)
```

## Key Features & Techniques

### 🎯 **Image Processing (Unit 1)**
- **6 filtering methods** including advanced bilateral filtering
- **4 thresholding techniques** with automatic parameter selection
- **5 edge detection algorithms** with parameter tuning
- **4 corner detection methods** including modern SIFT/ORB
- **7 morphological operations** for shape manipulation
- **2 texture analysis methods** for pattern recognition

### 🔍 **Shape Analysis (Unit 2)**
- **Connected component analysis** with labeling
- **Comprehensive moment calculation** including Hu invariants
- **Multiple boundary descriptors** (chain codes, Fourier)
- **Advanced shape recognition** with geometric classification
- **Distance transforms** for spatial analysis
- **Skeleton extraction** and thinning algorithms

### 📐 **Hough Transforms (Unit 3)**
- **Dual line detection methods** (standard + probabilistic)
- **RANSAC implementation** for robust geometric fitting
- **Multi-shape detection** (lines, circles, ellipses)
- **Real-world case study** (iris detection)
- **Generalized Hough Transform** for template matching

### 👁️ **Face & Motion Analysis (Units 4-5)**
- **Multi-modal face detection** (Haar + modern methods)
- **Eigenfaces implementation** with PCA-based recognition
- **Optical flow algorithms** (sparse + dense)
- **Advanced tracking methods** with multiple algorithms
- **Background modeling** with adaptive techniques
- **Particle filter tracking** for probabilistic estimation

## Technical Specifications

### Performance Features
- **Efficient implementations** using OpenCV and NumPy
- **Batch processing capabilities** for multiple images
- **Real-time processing** support for video/webcam
- **Comprehensive visualization** with matplotlib
- **Robust error handling** and user feedback

### Supported Formats
- **Images**: JPEG, PNG, BMP, TIFF
- **Videos**: MP4, AVI, MOV, MKV
- **Output**: PNG visualizations, CSV data exports

## Educational Value

This project covers **ALL 5 UNITS** from your computer vision curriculum:

1. ✅ **Unit 1**: Complete image processing pipeline
2. ✅ **Unit 2**: Comprehensive shape analysis toolkit  
3. ✅ **Unit 3**: Full Hough transform implementation
4. ✅ **Unit 4**: Vision and motion analysis systems
5. ✅ **Unit 5**: Real-world applications (face recognition, surveillance)

### Learning Outcomes Achieved

- **Classical CV Techniques**: Solid foundation in traditional methods
- **Modern Applications**: Practical implementation of current techniques
- **Mathematical Understanding**: Implementation reveals underlying mathematics
- **System Integration**: Complete pipeline from preprocessing to applications
- **Performance Analysis**: Comparative evaluation of different approaches

## Sample Results

The application generates comprehensive visualizations showing:
- Before/after comparisons for all techniques
- Parameter sensitivity analysis
- Performance metrics and statistics
- Real-time processing demonstrations
- Batch processing summaries

## Future Enhancements

Potential extensions to explore:
- **Deep Learning Integration**: CNN-based techniques
- **3D Vision**: Stereo vision and depth estimation
- **Advanced Tracking**: Multi-object tracking with occlusion handling
- **Real-time Applications**: Surveillance and monitoring systems
- **Mobile Deployment**: Smartphone-based CV applications

## Troubleshooting

### Common Issues

1. **OpenCV Installation**: Ensure opencv-contrib-python is installed
2. **Display Issues**: Check matplotlib backend settings
3. **Performance**: Large images may need resizing for real-time processing
4. **Dependencies**: All packages in requirements.txt must be installed

### System Requirements

- **Python**: 3.7 or higher
- **RAM**: Minimum 4GB (8GB recommended for video processing)
- **Storage**: 500MB for installation + space for output files
- **Display**: GUI requires display capability (not headless)

## Conclusion

This comprehensive computer vision project demonstrates mastery of fundamental and advanced CV techniques across all curriculum units. With **6+ major functionalities** implemented, it provides both educational value and practical applications, making it suitable for academic demonstration and real-world CV system development.

The modular design allows easy extension and modification, while the comprehensive GUI makes all techniques accessible to users of all skill levels.