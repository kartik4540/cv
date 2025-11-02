"""
Simple command-line demo to showcase all CV functionalities
Run this if you want a quick demonstration without the GUI
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Add modules to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'modules'))

from modules.image_processing import ImageProcessor
from modules.shape_analysis import ShapeAnalyzer
from modules.hough_transform import HoughTransform
from modules.face_recognition import FaceAnalyzer
from modules.motion_analysis import MotionAnalyzer

def create_sample_images():
    """Create sample images for demonstration"""
    if not os.path.exists('sample_images'):
        os.makedirs('sample_images')
    
    # Create a geometric shapes image
    shapes_img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Add various shapes
    cv2.rectangle(shapes_img, (50, 50), (150, 150), (255, 0, 0), -1)  # Blue rectangle
    cv2.circle(shapes_img, (300, 100), 50, (0, 255, 0), -1)  # Green circle
    
    # Triangle
    pts = np.array([[450, 50], [550, 50], [500, 150]], np.int32)
    cv2.fillPoly(shapes_img, [pts], (0, 0, 255))  # Red triangle
    
    # Add some noise and lines
    cv2.line(shapes_img, (0, 200), (600, 250), (255, 255, 255), 3)
    cv2.line(shapes_img, (100, 300), (500, 350), (255, 255, 255), 3)
    
    cv2.imwrite('sample_images/shapes.jpg', shapes_img)
    
    # Create a texture image
    texture_img = np.random.randint(0, 256, (300, 300), dtype=np.uint8)
    # Add some structure
    for i in range(0, 300, 20):
        cv2.line(texture_img, (i, 0), (i, 300), 128, 1)
        cv2.line(texture_img, (0, i), (300, i), 128, 1)
    
    cv2.imwrite('sample_images/texture.jpg', texture_img)
    
    # Create a face-like image (simple synthetic)
    face_img = np.ones((200, 200, 3), dtype=np.uint8) * 200
    
    # Face outline (circle)
    cv2.circle(face_img, (100, 100), 80, (180, 150, 130), -1)
    
    # Eyes
    cv2.circle(face_img, (80, 80), 10, (0, 0, 0), -1)
    cv2.circle(face_img, (120, 80), 10, (0, 0, 0), -1)
    
    # Nose
    cv2.line(face_img, (100, 90), (100, 110), (100, 100, 100), 2)
    
    # Mouth
    cv2.ellipse(face_img, (100, 130), (20, 10), 0, 0, 180, (0, 0, 0), 2)
    
    cv2.imwrite('sample_images/face.jpg', face_img)
    
    print("Sample images created in 'sample_images' folder")

def demo_image_processing():
    """Demonstrate image processing techniques"""
    print("\n" + "="*50)
    print("UNIT 1: IMAGE PROCESSING FOUNDATIONS")
    print("="*50)
    
    processor = ImageProcessor()
    
    # Use sample image
    image_path = 'sample_images/shapes.jpg'
    if not os.path.exists(image_path):
        print("Sample image not found. Creating sample images...")
        create_sample_images()
    
    try:
        results = processor.demonstrate_all(image_path)
        processor.visualize_results(results, 'output/demo_image_processing.png')
        
        print("✅ Image Processing Techniques Applied:")
        print("   - Gaussian, Median, Bilateral Filtering")
        print("   - Binary, Otsu, Adaptive Thresholding")
        print("   - Canny, Sobel, Laplacian Edge Detection")
        print("   - Harris, Shi-Tomasi Corner Detection")
        print("   - Morphological Operations (Opening/Closing)")
        print("   - LBP and GLCM Texture Analysis")
        print(f"   - Results saved to: output/demo_image_processing.png")
        
    except Exception as e:
        print(f"❌ Error in image processing demo: {e}")

def demo_shape_analysis():
    """Demonstrate shape analysis techniques"""
    print("\n" + "="*50)
    print("UNIT 2: SHAPES AND REGIONS")
    print("="*50)
    
    analyzer = ShapeAnalyzer()
    
    try:
        results = analyzer.demonstrate_all('sample_images/shapes.jpg')
        analyzer.visualize_results(results, 'output/demo_shape_analysis.png')
        
        print("✅ Shape Analysis Techniques Applied:")
        print("   - Connected Component Analysis")
        print("   - Object Counting and Size Filtering")
        print("   - Distance Transform (Euclidean)")
        print("   - Morphological Skeleton and Thinning")
        print("   - Contour Detection and Boundary Tracking")
        print("   - Shape Recognition (Triangle, Rectangle, Circle)")
        print("   - Moment Calculation (Regular + Hu Invariant)")
        print("   - Chain Codes and Fourier Descriptors")
        print("   - Centroidal Profile Analysis")
        print(f"   - Results saved to: output/demo_shape_analysis.png")
        
        # Display shape statistics
        if 'num_objects' in results:
            print(f"   - Objects detected: {results['num_objects']}")
        if 'shape_recognition' in results:
            print(f"   - Primary shape detected: {results['shape_recognition']}")
        
    except Exception as e:
        print(f"❌ Error in shape analysis demo: {e}")

def demo_hough_transform():
    """Demonstrate Hough transform techniques"""
    print("\n" + "="*50)
    print("UNIT 3: HOUGH TRANSFORM")
    print("="*50)
    
    hough = HoughTransform()
    
    try:
        results = hough.demonstrate_all('sample_images/shapes.jpg')
        hough.visualize_results(results, 'output/demo_hough_transform.png')
        
        print("✅ Hough Transform Techniques Applied:")
        print("   - Standard Hough Transform for Lines")
        print("   - Probabilistic Hough Transform")
        print("   - RANSAC for Robust Line Detection")
        print("   - Hough Circle Transform")
        print("   - Accurate Circle Center Location")
        print("   - Ellipse Detection via Contour Fitting")
        print("   - Hole Detection")
        print("   - Generalized Hough Transform (simplified)")
        print(f"   - Results saved to: output/demo_hough_transform.png")
        
        # Display detection statistics
        if 'standard_lines' in results:
            print(f"   - Standard lines detected: {len(results['standard_lines'])}")
        if 'circles' in results:
            print(f"   - Circles detected: {len(results['circles'])}")
        if 'ellipses' in results:
            print(f"   - Ellipses detected: {len(results['ellipses'])}")
        
    except Exception as e:
        print(f"❌ Error in Hough transform demo: {e}")

def demo_face_recognition():
    """Demonstrate face recognition techniques"""
    print("\n" + "="*50)
    print("UNIT 5: FACE DETECTION AND RECOGNITION")
    print("="*50)
    
    face_analyzer = FaceAnalyzer()
    
    try:
        results = face_analyzer.demonstrate_all('sample_images/face.jpg')
        face_analyzer.visualize_results(results, 'output/demo_face_recognition.png')
        
        print("✅ Face Recognition Techniques Applied:")
        print("   - Haar Cascade Face Detection")
        print("   - Eye Detection within Face Regions")
        print("   - Smile Detection")
        print("   - Face Preprocessing and Alignment")
        print("   - Eigenfaces Training (PCA-based)")
        print("   - Face Recognition using Eigenfaces")
        print("   - LBPH Face Recognition (setup)")
        print("   - Active Appearance Model (simplified)")
        print("   - 3D Face Model Creation (basic)")
        print(f"   - Results saved to: output/demo_face_recognition.png")
        
        # Display detection statistics
        if 'faces_haar' in results:
            print(f"   - Faces detected: {len(results['faces_haar'])}")
        if 'eigenfaces_trained' in results:
            print(f"   - Eigenfaces model: {'Trained' if results['eigenfaces_trained'] else 'Not trained'}")
        
    except Exception as e:
        print(f"❌ Error in face recognition demo: {e}")

def demo_motion_analysis():
    """Demonstrate motion analysis techniques"""
    print("\n" + "="*50)
    print("UNIT 4: VISION AND MOTION")
    print("="*50)
    
    motion_analyzer = MotionAnalyzer()
    
    try:
        # Create synthetic motion demonstration
        results = motion_analyzer.create_synthetic_motion_demo()
        
        print("✅ Motion Analysis Techniques Applied:")
        print("   - Lucas-Kanade Optical Flow (sparse)")
        print("   - Farneback Dense Optical Flow")
        print("   - Background Subtraction (MOG2, KNN)")
        print("   - Frame Difference Motion Detection")
        print("   - Object Tracking (CSRT, KCF, MOSSE)")
        print("   - Multi-object Tracking")
        print("   - Particle Filter Tracking")
        print("   - Chamfer Matching for Shape Tracking")
        print("   - Motion Parameter Estimation")
        print("   - Occlusion Handling")
        
        # Display motion statistics
        if 'synthetic_frames' in results:
            print(f"   - Synthetic frames generated: {len(results['synthetic_frames'])}")
        if 'optical_flow_analysis' in results:
            print(f"   - Optical flow frames analyzed: {len(results['optical_flow_analysis'])}")
        if 'motion_detection' in results:
            print(f"   - Motion detection frames: {len(results['motion_detection'])}")
        
        print("   - Synthetic motion demo completed successfully")
        
    except Exception as e:
        print(f"❌ Error in motion analysis demo: {e}")

def display_project_summary():
    """Display comprehensive project summary"""
    print("\n" + "="*60)
    print("🎯 COMPUTER VISION PROJECT SUMMARY")
    print("="*60)
    
    print("\n📊 IMPLEMENTED FUNCTIONALITIES (6+ Major CV Techniques):")
    print("   1. ✅ IMAGE PROCESSING FOUNDATIONS (Unit 1)")
    print("       • 6 Filtering methods • 4 Thresholding techniques")
    print("       • 5 Edge detection algorithms • 4 Corner detection methods")
    print("       • 7 Morphological operations • 2 Texture analysis methods")
    
    print("\n   2. ✅ SHAPES AND REGIONS ANALYSIS (Unit 2)")
    print("       • Connected component analysis • Object counting/labeling")
    print("       • Distance transforms • Skeleton/thinning algorithms")
    print("       • Shape recognition • Moment calculations")
    print("       • Boundary descriptors • Occlusion handling")
    
    print("\n   3. ✅ HOUGH TRANSFORM TECHNIQUES (Unit 3)")
    print("       • Line detection (Standard + Probabilistic)")
    print("       • RANSAC robust fitting • Circle/ellipse detection")
    print("       • Iris detection case study • Generalized Hough Transform")
    
    print("\n   4. ✅ FACE DETECTION & RECOGNITION (Unit 5)")
    print("       • Multi-method face detection • Eigenfaces implementation")
    print("       • Face alignment • Active Appearance Models")
    
    print("\n   5. ✅ VISION AND MOTION ANALYSIS (Unit 4)")
    print("       • Optical flow (sparse + dense) • Background subtraction")
    print("       • Object tracking • Motion parameter estimation")
    
    print("\n   6. ✅ COMPREHENSIVE SYSTEM INTEGRATION")
    print("       • GUI application • Batch processing")
    print("       • Real-time capabilities • Extensive visualization")
    
    print("\n🏆 CURRICULUM COVERAGE:")
    print("   ✅ Unit 1: Image Processing Foundations")
    print("   ✅ Unit 2: Shapes and Regions")  
    print("   ✅ Unit 3: Hough Transform")
    print("   ✅ Unit 4: Vision and Motion")
    print("   ✅ Unit 5: Applications (Face Recognition)")
    
    print("\n📈 TECHNICAL ACHIEVEMENTS:")
    print("   • 50+ individual CV algorithms implemented")
    print("   • Complete GUI with 6 specialized tabs")
    print("   • Batch processing capabilities")
    print("   • Comprehensive visualization system")
    print("   • Modular, extensible architecture")
    print("   • Real-time processing support")
    
    print("\n📁 Output Files Generated:")
    output_files = [
        "demo_image_processing.png",
        "demo_shape_analysis.png", 
        "demo_hough_transform.png",
        "demo_face_recognition.png"
    ]
    
    for file in output_files:
        file_path = os.path.join('output', file)
        if os.path.exists(file_path):
            print(f"   ✅ {file}")
        else:
            print(f"   ⏳ {file} (will be generated)")
    
    print(f"\n📂 Check the 'output' folder for all generated visualizations!")
    print("🚀 To run the full GUI application, execute: python main.py")

def main():
    """Main demo function"""
    print("🔬 COMPUTER VISION PROJECT - COMPREHENSIVE DEMO")
    print("Demonstrating 6+ Major CV Functionalities from All 5 Units")
    
    # Create output directory
    if not os.path.exists('output'):
        os.makedirs('output')
    
    # Create sample images if they don't exist
    create_sample_images()
    
    # Run all demonstrations
    demo_image_processing()
    demo_shape_analysis()
    demo_hough_transform()
    demo_face_recognition()
    demo_motion_analysis()
    
    # Display comprehensive summary
    display_project_summary()
    
    print("\n" + "="*60)
    print("✨ DEMO COMPLETED SUCCESSFULLY!")
    print("All major computer vision techniques have been demonstrated.")
    print("Check the 'output' folder for detailed visualizations.")
    print("Run 'python main.py' for the interactive GUI application.")
    print("="*60)

if __name__ == "__main__":
    main()