"""
Hough Transform Module
Implements line detection, circle detection, ellipse detection, and RANSAC algorithms
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict
import random
from scipy.optimize import least_squares

class HoughTransform:
    def __init__(self):
        """Initialize Hough Transform analyzer"""
        pass
    
    def detect_lines_standard(self, image: np.ndarray, rho: float = 1, theta: float = np.pi/180, 
                            threshold: int = 100) -> List[Tuple[float, float]]:
        """Standard Hough Transform for line detection"""
        # Convert to grayscale if needed
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Apply Hough Transform
        lines = cv2.HoughLines(edges, rho, theta, threshold)
        
        if lines is not None:
            return [(line[0][0], line[0][1]) for line in lines]
        return []
    
    def detect_lines_probabilistic(self, image: np.ndarray, rho: float = 1, theta: float = np.pi/180,
                                 threshold: int = 50, min_line_length: int = 50, 
                                 max_line_gap: int = 10) -> List[Tuple[int, int, int, int]]:
        """Probabilistic Hough Transform for line detection"""
        # Convert to grayscale if needed
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Apply Probabilistic Hough Transform
        lines = cv2.HoughLinesP(edges, rho, theta, threshold, 
                               minLineLength=min_line_length, maxLineGap=max_line_gap)
        
        if lines is not None:
            return [(line[0][0], line[0][1], line[0][2], line[0][3]) for line in lines]
        return []
    
    def foot_of_normal_method(self, image: np.ndarray) -> List[Tuple[float, float]]:
        """Foot-of-normal method for line parameterization"""
        lines = self.detect_lines_standard(image)
        foot_of_normal_lines = []
        
        for rho, theta in lines:
            # Convert to foot-of-normal representation
            x0 = rho * np.cos(theta)
            y0 = rho * np.sin(theta)
            foot_of_normal_lines.append((x0, y0))
        
        return foot_of_normal_lines
    
    def fit_line_least_squares(self, points: List[Tuple[int, int]]) -> Tuple[float, float]:
        """Fit line using least squares method"""
        if len(points) < 2:
            return None, None
        
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]
        
        # Fit line: y = mx + b
        A = np.vstack([x_coords, np.ones(len(x_coords))]).T
        m, b = np.linalg.lstsq(A, y_coords, rcond=None)[0]
        
        return m, b
    
    def ransac_line_detection(self, image: np.ndarray, iterations: int = 1000, 
                            threshold: float = 5.0, min_samples: int = 2) -> Dict:
        """RANSAC algorithm for robust line detection"""
        # Convert to grayscale and detect edges
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        edges = cv2.Canny(gray, 50, 150)
        edge_points = np.column_stack(np.where(edges > 0))
        
        if len(edge_points) < min_samples:
            return {'best_line': None, 'inliers': [], 'outliers': [], 'num_inliers': 0}
        
        best_line = None
        best_inliers = []
        max_inliers = 0
        
        for _ in range(iterations):
            # Randomly sample points
            sample_indices = random.sample(range(len(edge_points)), min_samples)
            sample_points = edge_points[sample_indices]
            
            # Fit line to sample
            if len(sample_points) >= 2:
                p1, p2 = sample_points[0], sample_points[1]
                
                # Calculate line parameters (ax + by + c = 0)
                if p2[1] - p1[1] != 0 or p2[0] - p1[0] != 0:
                    a = p2[1] - p1[1]
                    b = p1[0] - p2[0]
                    c = p2[0] * p1[1] - p1[0] * p2[1]
                    
                    # Normalize
                    norm = np.sqrt(a*a + b*b)
                    if norm > 0:
                        a, b, c = a/norm, b/norm, c/norm
                        
                        # Count inliers
                        inliers = []
                        for i, point in enumerate(edge_points):
                            distance = abs(a * point[1] + b * point[0] + c)
                            if distance < threshold:
                                inliers.append(i)
                        
                        if len(inliers) > max_inliers:
                            max_inliers = len(inliers)
                            best_line = (a, b, c)
                            best_inliers = inliers
        
        outliers = [i for i in range(len(edge_points)) if i not in best_inliers]
        
        return {
            'best_line': best_line,
            'inliers': [edge_points[i] for i in best_inliers],
            'outliers': [edge_points[i] for i in outliers],
            'num_inliers': len(best_inliers)
        }
    
    def ransac_line_fitting(self, edges: np.ndarray, image: np.ndarray) -> np.ndarray:
        """Apply RANSAC line fitting to edges and draw on image"""
        result = image.copy()
        ransac_result = self.ransac_line_detection(image)
        
        if ransac_result['best_line'] is not None:
            a, b, c = ransac_result['best_line']
            
            # Draw the best fit line
            h, w = image.shape[:2]
            
            # Calculate line endpoints
            if abs(b) > abs(a):
                x1, y1 = 0, int(-c/b)
                x2, y2 = w-1, int((-c - a*(w-1))/b)
            else:
                y1, x1 = 0, int(-c/a) if a != 0 else 0
                y2, x2 = h-1, int((-c - b*(h-1))/a) if a != 0 else 0
            
            # Clip to image bounds
            x1, y1 = max(0, min(w-1, x1)), max(0, min(h-1, y1))
            x2, y2 = max(0, min(w-1, x2)), max(0, min(h-1, y2))
            
            cv2.line(result, (x1, y1), (x2, y2), (0, 0, 255), 3)
            
            # Draw inliers
            for inlier in ransac_result['inliers'][:100]:  # Limit for visualization
                y, x = inlier[0], inlier[1]
                if 0 <= y < h and 0 <= x < w:
                    cv2.circle(result, (x, y), 2, (0, 255, 0), -1)
            
            # Draw outliers (sample)
            for outlier in ransac_result['outliers'][::10]:  # Sample outliers
                y, x = outlier[0], outlier[1]
                if 0 <= y < h and 0 <= x < w:
                    cv2.circle(result, (x, y), 1, (255, 0, 0), -1)
        
        return result
    
    def detect_circles(self, image: np.ndarray, dp: float = 1, min_dist: int = 50,
                      param1: int = 50, param2: int = 30, min_radius: int = 0, 
                      max_radius: int = 0) -> List[Tuple[int, int, int]]:
        """Hough Circle Transform for circle detection"""
        # Convert to grayscale if needed
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Detect circles using HoughCircles
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp, min_dist,
                                  param1=param1, param2=param2, 
                                  minRadius=min_radius, maxRadius=max_radius)
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            return [(x, y, r) for x, y, r in circles]
        return []
    
    def accurate_center_location(self, image: np.ndarray, circles: List[Tuple[int, int, int]]) -> List[Tuple[float, float, int]]:
        """Refine circle center locations for higher accuracy"""
        refined_circles = []
        
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        for x, y, r in circles:
            # Extract region around the circle
            roi_size = r + 10
            x1, y1 = max(0, x - roi_size), max(0, y - roi_size)
            x2, y2 = min(gray.shape[1], x + roi_size), min(gray.shape[0], y + roi_size)
            
            roi = gray[y1:y2, x1:x2]
            
            # Apply edge detection to ROI
            edges = cv2.Canny(roi, 50, 150)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Find the contour that best fits a circle
                best_contour = max(contours, key=cv2.contourArea)
                
                # Fit minimum enclosing circle
                (refined_x, refined_y), refined_r = cv2.minEnclosingCircle(best_contour)
                
                # Convert back to original coordinates
                refined_x += x1
                refined_y += y1
                
                refined_circles.append((refined_x, refined_y, int(refined_r)))
            else:
                refined_circles.append((float(x), float(y), r))
        
        return refined_circles
    
    def detect_ellipses(self, image: np.ndarray) -> List[Dict]:
        """Ellipse detection using contour fitting"""
        # Convert to grayscale if needed
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        ellipses = []
        for contour in contours:
            # Need at least 5 points to fit an ellipse
            if len(contour) >= 5:
                ellipse = cv2.fitEllipse(contour)
                center, axes, angle = ellipse
                
                ellipses.append({
                    'center': center,
                    'axes': axes,
                    'angle': angle,
                    'area': np.pi * axes[0]/2 * axes[1]/2,
                    'contour_area': cv2.contourArea(contour)
                })
        
        return ellipses
    
    def human_iris_detection(self, eye_image: np.ndarray) -> Dict:
        """Case study: Human iris location using Hough circles"""
        # Convert to grayscale if needed
        if len(eye_image.shape) > 2:
            gray = cv2.cvtColor(eye_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = eye_image.copy()
        
        # Apply histogram equalization
        equalized = cv2.equalizeHist(gray)
        
        # Detect circles (iris and pupil)
        circles = cv2.HoughCircles(equalized, cv2.HOUGH_GRADIENT, 1, 30,
                                  param1=50, param2=30, minRadius=10, maxRadius=100)
        
        iris_data = {'pupil': None, 'iris': None, 'circles': []}
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            iris_data['circles'] = [(x, y, r) for x, y, r in circles]
            
            # Sort circles by radius (pupil should be smaller)
            sorted_circles = sorted(circles, key=lambda c: c[2])
            
            if len(sorted_circles) >= 1:
                iris_data['pupil'] = sorted_circles[0]  # Smallest circle (pupil)
            if len(sorted_circles) >= 2:
                iris_data['iris'] = sorted_circles[1]   # Second smallest (iris)
        
        return iris_data
    
    def detect_holes(self, image: np.ndarray) -> List[Tuple[int, int, int]]:
        """Detect circular holes in objects"""
        # Convert to grayscale if needed
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Invert image to make holes appear as bright circles
        inverted = cv2.bitwise_not(gray)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(inverted, (5, 5), 0)
        
        # Detect circles
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, 1, 20,
                                  param1=50, param2=30, minRadius=5, maxRadius=50)
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            return [(x, y, r) for x, y, r in circles]
        return []
    
    def generalized_hough_transform(self, template: np.ndarray, image: np.ndarray, 
                                  scale_range: Tuple[float, float] = (0.5, 2.0),
                                  angle_range: Tuple[int, int] = (0, 360)) -> List[Dict]:
        """Generalized Hough Transform for arbitrary shape detection"""
        # This is a simplified implementation
        # In practice, GHT is quite complex and would require more sophisticated implementation
        
        # Convert images to grayscale
        if len(template.shape) > 2:
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        else:
            template_gray = template.copy()
            
        if len(image.shape) > 2:
            image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            image_gray = image.copy()
        
        # Use template matching as a simplified GHT
        result = cv2.matchTemplate(image_gray, template_gray, cv2.TM_CCOEFF_NORMED)
        
        # Find locations where the matching result exceeds threshold
        threshold = 0.7
        locations = np.where(result >= threshold)
        
        matches = []
        for pt in zip(*locations[::-1]):  # Switch columns and rows
            matches.append({
                'location': pt,
                'confidence': result[locations[1][0], locations[0][0]],
                'scale': 1.0,  # Simplified - no actual scale detection
                'angle': 0     # Simplified - no actual rotation detection
            })
        
        return matches
    
    def demonstrate_all(self, image_path: str) -> Dict:
        """Demonstrate all Hough Transform techniques"""
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        results = {}
        results['original'] = image
        
        # Line detection
        standard_lines = self.detect_lines_standard(image)
        probabilistic_lines = self.detect_lines_probabilistic(image)
        
        results['standard_lines'] = standard_lines
        results['probabilistic_lines'] = probabilistic_lines
        
        # Draw lines on image
        line_image = image.copy()
        
        # Draw standard Hough lines
        for rho, theta in standard_lines[:10]:  # Limit to first 10 lines
            a = np.cos(theta)
            b = np.sin(theta)
            x0 = a * rho
            y0 = b * rho
            x1 = int(x0 + 1000 * (-b))
            y1 = int(y0 + 1000 * (a))
            x2 = int(x0 - 1000 * (-b))
            y2 = int(y0 - 1000 * (a))
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 0, 255), 2)
        
        # Draw probabilistic Hough lines
        for x1, y1, x2, y2 in probabilistic_lines[:10]:  # Limit to first 10 lines
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        results['lines_detected'] = line_image
        
        # RANSAC line detection
        ransac_result = self.ransac_line_detection(image)
        results['ransac_line'] = ransac_result
        
        # Circle detection
        circles = self.detect_circles(image)
        results['circles'] = circles
        
        # Draw circles
        circle_image = image.copy()
        for x, y, r in circles:
            cv2.circle(circle_image, (x, y), r, (255, 0, 0), 2)
            cv2.circle(circle_image, (x, y), 2, (0, 0, 255), 3)
        results['circles_detected'] = circle_image
        
        # Accurate center location
        if circles:
            refined_circles = self.accurate_center_location(image, circles)
            results['refined_circles'] = refined_circles
        
        # Ellipse detection
        ellipses = self.detect_ellipses(image)
        results['ellipses'] = ellipses
        
        # Draw ellipses
        ellipse_image = image.copy()
        for ellipse_data in ellipses:
            center = tuple(map(int, ellipse_data['center']))
            axes = tuple(map(int, [ax/2 for ax in ellipse_data['axes']]))
            angle = int(ellipse_data['angle'])
            cv2.ellipse(ellipse_image, center, axes, angle, 0, 360, (255, 0, 255), 2)
        results['ellipses_detected'] = ellipse_image
        
        # Hole detection
        holes = self.detect_holes(image)
        results['holes'] = holes
        
        return results

if __name__ == "__main__":
    # Example usage
    hough = HoughTransform()
    
    print("Hough Transform module created successfully!")
    print("Available methods:")
    print("- Standard Hough Transform for lines")
    print("- Probabilistic Hough Transform for lines")
    print("- Foot-of-normal method")
    print("- RANSAC for robust line detection")
    print("- Hough Circle Transform")
    print("- Accurate circle center location")
    print("- Ellipse detection")
    print("- Human iris detection (case study)")
    print("- Hole detection")
    print("- Generalized Hough Transform (simplified)")