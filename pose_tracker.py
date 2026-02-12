import cv2
import numpy as np
import time
import logging
from pytube import YouTube
import tempfile
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PoseTracker:
    def __init__(self):
        try:
            # Video capture and processing settings
            self.video_capture = None
            self.video_player = None
            self.frame_width = 640
            self.frame_height = 480
            self.target_fps = 30
            
            # Motion detection settings
            self.prev_frame = None
            self.motion_threshold = 25
            self.min_contour_area = 500
            
            # Tracking variables
            self.is_tracking = False
            self.counter = 0
            self.stage = None
            self.feedback = {'accuracy': 0, 'message': ''}
            
            # Performance monitoring
            self.fps = 0
            self.frame_time = time.time()
            self.frame_count = 0
            
            logger.info("PoseTracker initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing PoseTracker: {str(e)}")
            raise
        
    def detect_motion(self, frame):
        """Detect motion in frame using frame differencing"""
        try:
            # Convert frame to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)
            
            if self.prev_frame is None:
                self.prev_frame = gray
                return frame, 0
                
            # Calculate absolute difference between frames
            frame_diff = cv2.absdiff(gray, self.prev_frame)
            
            # Apply threshold to get binary image
            _, thresh = cv2.threshold(frame_diff, self.motion_threshold, 255, cv2.THRESH_BINARY)
            
            # Dilate the thresholded image to fill in holes
            thresh = cv2.dilate(thresh, None, iterations=2)
            
            # Find contours
            contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Draw contours
            motion_frame = frame.copy()
            motion_area = 0
            
            for contour in contours:
                if cv2.contourArea(contour) < self.min_contour_area:
                    continue
                    
                (x, y, w, h) = cv2.boundingRect(contour)
                cv2.rectangle(motion_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                motion_area += w * h
                
            # Calculate motion percentage
            total_area = frame.shape[0] * frame.shape[1]
            motion_percentage = (motion_area / total_area) * 100
            
            # Update previous frame
            self.prev_frame = gray
            
            return motion_frame, motion_percentage
            
        except Exception as e:
            logger.error(f"Error in motion detection: {str(e)}")
            return frame, 0
            
    def process_frame(self, frame):
        """Process a single frame for motion detection and tracking"""
        try:
            # Calculate FPS
            self.frame_count += 1
            if self.frame_count % 30 == 0:
                current_time = time.time()
                self.fps = 30 / (current_time - self.frame_time)
                self.frame_time = current_time
            
            # Detect motion
            motion_frame, motion_percentage = self.detect_motion(frame)
            
            # Update counter based on motion
            if motion_percentage > 5:  # Significant motion detected
                if self.stage != "moving":
                    self.stage = "moving"
                    self.counter += 1
            else:
                self.stage = "resting"
            
            # Display counter and performance info
            cv2.putText(motion_frame, f'Reps: {self.counter}', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(motion_frame, f'Stage: {self.stage}', (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(motion_frame, f'FPS: {int(self.fps)}', (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(motion_frame, f'Motion: {motion_percentage:.1f}%', (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            return motion_frame
            
        except Exception as e:
            logger.error(f"Error processing frame: {str(e)}")
            return frame
            
    def initialize_camera(self):
        """Initialize the camera"""
        try:
            # Release any existing capture
            if self.video_capture:
                self.video_capture.release()
                self.video_capture = None

            # Try different camera indices
            for index in range(2):  # Try camera index 0 and 1
                try:
                    self.video_capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
                    if self.video_capture.isOpened():
                        break
                except:
                    continue

            # If still no camera, try without DSHOW
            if not self.video_capture or not self.video_capture.isOpened():
                self.video_capture = cv2.VideoCapture(0)

            if not self.video_capture.isOpened():
                raise Exception("Could not access webcam. Please check if camera is connected and not in use by another application.")

            # Set camera properties
            self.video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self.video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            self.video_capture.set(cv2.CAP_PROP_FPS, self.target_fps)

            # Test camera read
            ret, frame = self.video_capture.read()
            if not ret or frame is None:
                raise Exception("Could not read from camera. Please check camera permissions.")

            logger.info("Camera initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Error initializing camera: {str(e)}")
            if self.video_capture:
                self.video_capture.release()
                self.video_capture = None
            raise

    def start_tracking(self, video_id):
        """Start tracking with a YouTube video"""
        try:
            # Stop any existing tracking
            self.stop_tracking()
            
            # Initialize camera first
            if not self.initialize_camera():
                raise Exception("Failed to initialize camera")
            
            # Download YouTube video
            logger.info(f"Downloading YouTube video: {video_id}")
            yt = YouTube(f'https://www.youtube.com/watch?v={video_id}')
            temp_dir = tempfile.gettempdir()
            video_path = os.path.join(temp_dir, f'{video_id}.mp4')
            yt.streams.filter(progressive=True, file_extension='mp4').first().download(
                output_path=temp_dir,
                filename=f'{video_id}.mp4'
            )
            
            # Initialize video player for YouTube video
            self.video_player = cv2.VideoCapture(video_path)
            if not self.video_player.isOpened():
                raise Exception("Could not open exercise video")
            
            self.is_tracking = True
            logger.info("Tracking started successfully")
            
        except Exception as e:
            logger.error(f"Error starting tracking: {str(e)}")
            self.stop_tracking()
            raise

    def generate_frames(self):
        """Generator function for video streaming"""
        while self.is_tracking:
            try:
                # Read webcam frame
                success_cam, frame_cam = self.video_capture.read()
                if not success_cam:
                    logger.error("Failed to read from webcam")
                    break

                # Read video frame
                success_vid, frame_vid = self.video_player.read()
                if not success_vid:
                    self.video_player.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

                # Process frames
                frame_cam = self.process_frame(frame_cam)
                frame_vid = self.process_frame(frame_vid)

                # Combine frames side by side
                combined_frame = np.hstack((frame_cam, frame_vid))

                # Convert to jpg for streaming
                ret, buffer = cv2.imencode('.jpg', combined_frame)
                frame = buffer.tobytes()

                yield (b'--frame\r\n'
                      b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

            except Exception as e:
                logger.error(f"Error in frame generation: {str(e)}")
                break

    def stop_tracking(self):
        """Stop tracking and release resources"""
        self.is_tracking = False
        if self.video_capture:
            self.video_capture.release()
            self.video_capture = None
            logger.info("Webcam released")
        if self.video_player:
            self.video_player.release()
            self.video_player = None
            logger.info("Video player released")
        self.prev_frame = None
        
    def get_feedback(self):
        """Get current feedback"""
        return {
            'counter': self.counter,
            'stage': self.stage,
            'fps': int(self.fps),
            'message': f"Reps: {self.counter}, Stage: {self.stage}"
        }

# Create global pose tracker instance
pose_tracker = PoseTracker()