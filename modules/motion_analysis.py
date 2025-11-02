"""
Motion Analysis Module
Implements optical flow, background subtraction, object tracking, and motion detection
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict, Any
from collections import deque

class MotionAnalyzer:
    def __init__(self):
        """Initialize Motion Analyzer"""
        # Background subtractors
        self.bg_subtractor_mog2 = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
        self.bg_subtractor_knn = cv2.createBackgroundSubtractorKNN(detectShadows=True)
        
        # Tracking variables
        self.trackers = []
        self.track_points = []
        self.track_history = deque(maxlen=30)
        
        # Optical flow parameters
        self.lk_params = dict(winSize=(15, 15),
                             maxLevel=2,
                             criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        
        # Feature detector for corner tracking
        self.feature_params = dict(maxCorners=100,
                                  qualityLevel=0.3,
                                  minDistance=7,
                                  blockSize=7)
    
    def optical_flow_lucas_kanade(self, prev_frame: np.ndarray, current_frame: np.ndarray, 
                                 points: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lucas-Kanade optical flow tracking"""
        # Convert to grayscale if needed
        if len(prev_frame.shape) > 2:
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        else:
            prev_gray = prev_frame.copy()
            
        if len(current_frame.shape) > 2:
            curr_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = current_frame.copy()
        
        # If no points provided, detect good features to track
        if points is None:
            points = cv2.goodFeaturesToTrack(prev_gray, **self.feature_params)
        
        if points is not None and len(points) > 0:
            # Calculate optical flow
            next_points, status, error = cv2.calcOpticalFlowPyrLK(
                prev_gray, curr_gray, points, None, **self.lk_params)
            
            # Select good points
            good_new = next_points[status == 1]
            good_old = points[status == 1]
            
            return good_new, good_old, status
        else:
            return np.array([]), np.array([]), np.array([])
    
    def optical_flow_farneback(self, prev_frame: np.ndarray, current_frame: np.ndarray) -> np.ndarray:
        """Dense optical flow using Farneback algorithm"""
        # Convert to grayscale if needed
        if len(prev_frame.shape) > 2:
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        else:
            prev_gray = prev_frame.copy()
            
        if len(current_frame.shape) > 2:
            curr_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = current_frame.copy()
        
        # Calculate dense optical flow
        flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        
        return flow
    
    def visualize_optical_flow(self, image: np.ndarray, flow: np.ndarray, step: int = 16) -> np.ndarray:
        """Visualize dense optical flow as arrows"""
        h, w = image.shape[:2]
        y, x = np.mgrid[step/2:h:step, step/2:w:step].reshape(2, -1).astype(int)
        fx, fy = flow[y, x].T
        
        # Create lines showing flow direction
        lines = np.vstack([x, y, x+fx, y+fy]).T.reshape(-1, 2, 2)
        lines = np.int32(lines + 0.5)
        
        # Draw flow vectors
        vis = image.copy()
        cv2.polylines(vis, lines, 0, (0, 255, 0))
        
        # Draw points
        for (x1, y1), (x2, y2) in lines:
            cv2.circle(vis, (x1, y1), 1, (0, 255, 0), -1)
        
        return vis
    
    def background_subtraction_mog2(self, frame: np.ndarray, learning_rate: float = -1) -> np.ndarray:
        """Background subtraction using MOG2 algorithm"""
        fg_mask = self.bg_subtractor_mog2.apply(frame, learningRate=learning_rate)
        return fg_mask
    
    def background_subtraction_knn(self, frame: np.ndarray, learning_rate: float = -1) -> np.ndarray:
        """Background subtraction using KNN algorithm"""
        fg_mask = self.bg_subtractor_knn.apply(frame, learningRate=learning_rate)
        return fg_mask
    
    def background_subtraction_frame_difference(self, prev_frame: np.ndarray, 
                                              current_frame: np.ndarray, threshold: int = 30) -> np.ndarray:
        """Simple background subtraction using frame difference"""
        # Convert to grayscale if needed
        if len(prev_frame.shape) > 2:
            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        else:
            prev_gray = prev_frame.copy()
            
        if len(current_frame.shape) > 2:
            curr_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = current_frame.copy()
        
        # Calculate absolute difference
        diff = cv2.absdiff(prev_gray, curr_gray)
        
        # Apply threshold
        _, fg_mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        
        return fg_mask
    
    def motion_detection_simple(self, prev_frame: np.ndarray, current_frame: np.ndarray, 
                               threshold: int = 30, min_area: int = 500) -> List[Tuple[int, int, int, int]]:
        """Simple motion detection using frame difference"""
        # Get foreground mask
        fg_mask = self.background_subtraction_frame_difference(prev_frame, current_frame, threshold)
        
        # Apply morphological operations to reduce noise
        kernel = np.ones((5, 5), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area
        motion_regions = []
        for contour in contours:
            if cv2.contourArea(contour) > min_area:
                x, y, w, h = cv2.boundingRect(contour)
                motion_regions.append((x, y, w, h))
        
        return motion_regions
    
    def create_tracker(self, tracker_type: str = 'CSRT') -> Any:
        """Create object tracker"""
        if tracker_type == 'CSRT':
            return cv2.TrackerCSRT_create()
        elif tracker_type == 'KCF':
            return cv2.TrackerKCF_create()
        elif tracker_type == 'MOSSE':
            return cv2.TrackerMOSSE_create()
        elif tracker_type == 'MIL':
            return cv2.TrackerMIL_create()
        else:
            return cv2.TrackerCSRT_create()  # Default
    
    def initialize_tracking(self, frame: np.ndarray, bbox: Tuple[int, int, int, int], 
                          tracker_type: str = 'CSRT') -> Any:
        """Initialize object tracking"""
        tracker = self.create_tracker(tracker_type)
        success = tracker.init(frame, bbox)
        
        if success:
            self.trackers.append(tracker)
            return tracker
        return None
    
    def update_tracking(self, frame: np.ndarray, tracker: Any) -> Tuple[bool, Tuple[int, int, int, int]]:
        """Update object tracking"""
        success, bbox = tracker.update(frame)
        return success, bbox
    
    def multi_object_tracking(self, frame: np.ndarray, bboxes: List[Tuple[int, int, int, int]], 
                            tracker_type: str = 'CSRT') -> List[Dict]:
        """Initialize multiple object tracking"""
        trackers = []
        
        for i, bbox in enumerate(bboxes):
            tracker = self.create_tracker(tracker_type)
            success = tracker.init(frame, bbox)
            
            if success:
                trackers.append({
                    'id': i,
                    'tracker': tracker,
                    'bbox': bbox,
                    'active': True
                })
        
        return trackers
    
    def chamfer_matching(self, template: np.ndarray, image: np.ndarray) -> Tuple[int, int, float]:
        """Chamfer matching for shape-based tracking"""
        # Convert to grayscale and extract edges
        if len(template.shape) > 2:
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        else:
            template_gray = template.copy()
            
        if len(image.shape) > 2:
            image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            image_gray = image.copy()
        
        # Extract edges
        template_edges = cv2.Canny(template_gray, 50, 150)
        image_edges = cv2.Canny(image_gray, 50, 150)
        
        # Compute distance transform of image edges
        image_dt = cv2.distanceTransform(255 - image_edges, cv2.DIST_L2, 5)
        
        # Template matching using normalized cross correlation
        result = cv2.matchTemplate(image_dt, template_edges.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        
        # Find best match location
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
        
        return max_loc[0], max_loc[1], max_val
    
    def particle_filter_tracking(self, frame: np.ndarray, target_histogram: np.ndarray, 
                                particles: np.ndarray, num_particles: int = 100) -> np.ndarray:
        """Simplified particle filter for tracking"""
        # This is a simplified implementation of particle filter
        h, w = frame.shape[:2]
        
        # Initialize particles if not provided
        if particles is None or len(particles) == 0:
            particles = np.random.rand(num_particles, 4)
            particles[:, 0] *= w  # x position
            particles[:, 1] *= h  # y position
            particles[:, 2] = 50  # width
            particles[:, 3] = 50  # height
        
        # Predict step (add noise)
        noise = np.random.normal(0, 5, particles.shape)
        particles += noise
        
        # Ensure particles stay within frame bounds
        particles[:, 0] = np.clip(particles[:, 0], 0, w-1)
        particles[:, 1] = np.clip(particles[:, 1], 0, h-1)
        
        # Update step (calculate weights based on histogram similarity)
        weights = np.zeros(num_particles)
        
        for i, particle in enumerate(particles):
            x, y, pw, ph = particle.astype(int)
            
            # Extract region
            x1, y1 = max(0, x-pw//2), max(0, y-ph//2)
            x2, y2 = min(w, x+pw//2), min(h, y+ph//2)
            
            if x2 > x1 and y2 > y1:
                region = frame[y1:y2, x1:x2]
                
                # Calculate histogram
                if len(region.shape) == 3:
                    hist = cv2.calcHist([region], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
                else:
                    hist = cv2.calcHist([region], [0], None, [256], [0, 256])
                
                hist = cv2.normalize(hist, hist).flatten()
                
                # Compare with target histogram
                similarity = cv2.compareHist(hist, target_histogram, cv2.HISTCMP_CORREL)
                weights[i] = max(0, similarity)
        
        # Normalize weights
        if np.sum(weights) > 0:
            weights /= np.sum(weights)
        else:
            weights = np.ones(num_particles) / num_particles
        
        # Resample particles
        indices = np.random.choice(num_particles, num_particles, p=weights)
        particles = particles[indices]
        
        # Estimate position (weighted average)
        if np.sum(weights) > 0:
            estimated_pos = np.average(particles, axis=0, weights=weights)
        else:
            estimated_pos = np.mean(particles, axis=0)
        
        return particles, estimated_pos
    
    def handle_occlusion_tracking(self, frame: np.ndarray, bbox: Tuple[int, int, int, int], 
                                 template: np.ndarray, occlusion_threshold: float = 0.3) -> Dict:
        """Handle occlusion in tracking"""
        x, y, w, h = bbox
        
        # Extract current region
        current_region = frame[y:y+h, x:x+w]
        
        # Calculate similarity with template
        if current_region.shape == template.shape:
            # Normalized cross correlation
            result = cv2.matchTemplate(current_region, template, cv2.TM_CCOEFF_NORMED)
            similarity = result[0, 0] if result.size > 0 else 0
        else:
            # Resize and compare
            resized_region = cv2.resize(current_region, (template.shape[1], template.shape[0]))
            result = cv2.matchTemplate(resized_region, template, cv2.TM_CCOEFF_NORMED)
            similarity = result[0, 0] if result.size > 0 else 0
        
        # Determine if occluded
        is_occluded = similarity < occlusion_threshold
        
        return {
            'is_occluded': is_occluded,
            'similarity': similarity,
            'bbox': bbox,
            'confidence': 1.0 - is_occluded
        }
    
    def estimate_motion_parameters(self, prev_points: np.ndarray, curr_points: np.ndarray) -> Dict:
        """Estimate motion parameters from point correspondences"""
        if len(prev_points) < 2 or len(curr_points) < 2:
            return {'translation': (0, 0), 'rotation': 0, 'scale': 1.0}
        
        # Calculate translation (mean displacement)
        translation = np.mean(curr_points - prev_points, axis=0)
        
        # Calculate centroid
        prev_centroid = np.mean(prev_points, axis=0)
        curr_centroid = np.mean(curr_points, axis=0)
        
        # Center points
        prev_centered = prev_points - prev_centroid
        curr_centered = curr_points - curr_centroid
        
        # Calculate scale (ratio of distances from centroid)
        prev_distances = np.linalg.norm(prev_centered, axis=1)
        curr_distances = np.linalg.norm(curr_centered, axis=1)
        
        # Avoid division by zero
        valid_indices = prev_distances > 0
        if np.sum(valid_indices) > 0:
            scale = np.mean(curr_distances[valid_indices] / prev_distances[valid_indices])
        else:
            scale = 1.0
        
        # Calculate rotation (simplified)
        if len(prev_points) >= 2:
            # Use first two points to estimate rotation
            p1_prev, p2_prev = prev_centered[0], prev_centered[1]
            p1_curr, p2_curr = curr_centered[0], curr_centered[1]
            
            # Calculate angles
            angle_prev = np.arctan2(p2_prev[1] - p1_prev[1], p2_prev[0] - p1_prev[0])
            angle_curr = np.arctan2(p2_curr[1] - p1_curr[1], p2_curr[0] - p1_curr[0])
            
            rotation = angle_curr - angle_prev
        else:
            rotation = 0
        
        return {
            'translation': tuple(translation),
            'rotation': rotation,
            'scale': scale,
            'prev_centroid': tuple(prev_centroid),
            'curr_centroid': tuple(curr_centroid)
        }
    
    def demonstrate_motion_analysis(self, video_path: Optional[str] = None, 
                                  use_webcam: bool = False) -> Dict:
        """Demonstrate motion analysis techniques"""
        if use_webcam:
            cap = cv2.VideoCapture(0)
        elif video_path:
            cap = cv2.VideoCapture(video_path)
        else:
            # Create synthetic motion for demonstration
            return self.create_synthetic_motion_demo()
        
        if not cap.isOpened():
            raise ValueError("Cannot open video source")
        
        results = {
            'frames_processed': 0,
            'optical_flow_points': [],
            'motion_regions': [],
            'tracking_results': []
        }
        
        # Read first frame
        ret, prev_frame = cap.read()
        if not ret:
            cap.release()
            return results
        
        # Process a few frames for demonstration
        frame_count = 0
        max_frames = 10  # Limit for demonstration
        
        while ret and frame_count < max_frames:
            ret, curr_frame = cap.read()
            if not ret:
                break
            
            # Optical flow
            points_new, points_old, status = self.optical_flow_lucas_kanade(prev_frame, curr_frame)
            if len(points_new) > 0:
                results['optical_flow_points'].append({
                    'frame': frame_count,
                    'points_old': points_old,
                    'points_new': points_new
                })
            
            # Motion detection
            motion_regions = self.motion_detection_simple(prev_frame, curr_frame)
            if motion_regions:
                results['motion_regions'].append({
                    'frame': frame_count,
                    'regions': motion_regions
                })
            
            # Background subtraction
            fg_mask_mog2 = self.background_subtraction_mog2(curr_frame)
            
            prev_frame = curr_frame
            frame_count += 1
        
        results['frames_processed'] = frame_count
        cap.release()
        
        return results
    
    def create_synthetic_motion_demo(self) -> Dict:
        """Create synthetic motion demonstration"""
        # Create synthetic frames with moving objects
        frames = []
        h, w = 400, 600
        
        for i in range(10):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            
            # Moving circle
            center_x = 100 + i * 30
            center_y = 200 + int(50 * np.sin(i * 0.5))
            cv2.circle(frame, (center_x, center_y), 30, (0, 255, 0), -1)
            
            # Moving rectangle
            rect_x = 50 + i * 20
            rect_y = 100
            cv2.rectangle(frame, (rect_x, rect_y), (rect_x + 40, rect_y + 60), (255, 0, 0), -1)
            
            frames.append(frame)
        
        # Analyze synthetic motion
        results = {
            'synthetic_frames': frames,
            'optical_flow_analysis': [],
            'motion_detection': []
        }
        
        for i in range(1, len(frames)):
            # Optical flow between consecutive frames
            points_new, points_old, _ = self.optical_flow_lucas_kanade(frames[i-1], frames[i])
            results['optical_flow_analysis'].append({
                'frame': i,
                'num_points': len(points_new)
            })
            
            # Motion detection
            motion_regions = self.motion_detection_simple(frames[i-1], frames[i])
            results['motion_detection'].append({
                'frame': i,
                'num_regions': len(motion_regions)
            })
        
        return results

if __name__ == "__main__":
    # Example usage
    motion_analyzer = MotionAnalyzer()
    
    print("Motion Analysis module created successfully!")
    print("Available methods:")
    print("- Lucas-Kanade optical flow")
    print("- Farneback dense optical flow")
    print("- Background subtraction (MOG2, KNN, Frame Difference)")
    print("- Motion detection")
    print("- Object tracking (CSRT, KCF, MOSSE, MIL)")
    print("- Multi-object tracking")
    print("- Chamfer matching")
    print("- Particle filter tracking")
    print("- Occlusion handling")
    print("- Motion parameter estimation")