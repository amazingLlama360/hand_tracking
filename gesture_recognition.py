import cv2
import mediapipe as mp
import numpy as np
import math

class GestureRecognizer:
    def __init__(self):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Define gesture thresholds
        self.finger_tip_ids = [4, 8, 12, 16, 20]  # Thumb, index, middle, ring, pinky tips
        
    def process_frame(self, img):
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Process the image
        results = self.hands.process(img_rgb)
        
        # List for hand landmark positions
        all_hands = []
        h, w, c = img.shape
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw landmarks
                self.mp_draw.draw_landmarks(img, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                
                # Collect landmark positions
                landmarks = []
                for lm in hand_landmarks.landmark:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    landmarks.append([cx, cy])
                
                all_hands.append(landmarks)
        
        return img, all_hands
    
    def recognize_gesture(self, img, landmarks):
        """Recognize gestures based on hand landmarks"""
        if not landmarks:
            return img, "No Hand"
        
        # Get hand landmarks
        hand_landmarks = landmarks[0]  # Use the first detected hand
        
        # Check if fingers are up or down
        fingers_up = self._count_fingers_up(hand_landmarks)
        
        # Recognize gestures
        gesture = self._identify_gesture(fingers_up, hand_landmarks)
        
        # Display gesture on image
        cv2.putText(img, f"Gesture: {gesture}", (10, 50), cv2.FONT_HERSHEY_PLAIN, 
                    2, (255, 0, 255), 2)
        
        return img, gesture
    
    def _count_fingers_up(self, landmarks):
        """Count how many fingers are up"""
        fingers = []
        
        # Thumb (special case - compare with wrist)
        if landmarks[4][0] > landmarks[3][0]:  # For right hand
            fingers.append(1)
        else:
            fingers.append(0)
        
        # 4 Fingers
        for id in range(1, 5):
            if landmarks[self.finger_tip_ids[id]][1] < landmarks[self.finger_tip_ids[id] - 2][1]:
                fingers.append(1)  # Finger is up
            else:
                fingers.append(0)  # Finger is down
                
        return fingers
    
    def _identify_gesture(self, fingers_up, landmarks):
        """Identify specific gestures based on fingers up/down"""
        finger_sum = sum(fingers_up)
        
        # Check for specific gestures
        if finger_sum == 0:
            return "Fist"
        elif finger_sum == 1 and fingers_up[1] == 1:
            return "Pointing"
        elif finger_sum == 2 and fingers_up[0] == 1 and fingers_up[1] == 1:
            # Check if thumb and index are close (pinch)
            thumb_tip = landmarks[4]
            index_tip = landmarks[8]
            distance = math.sqrt((thumb_tip[0] - index_tip[0])**2 + 
                               (thumb_tip[1] - index_tip[1])**2)
            if distance < 40:  # Threshold for pinch
                return "Pinch"
            else:
                return "Peace"
        elif finger_sum == 5:
            return "Open Hand"
        elif fingers_up == [0, 1, 1, 0, 0]:
            return "Victory"
        elif fingers_up == [1, 0, 0, 0, 1]:
            return "Rock On"
        else:
            return f"Fingers: {finger_sum}"

def main():
    cap = cv2.VideoCapture(0)
    
    # Set camera resolution (if needed)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    recognizer = GestureRecognizer()
    
    while True:
        success, img = cap.read()
        if not success:
            print("Failed to get frame from camera")
            break
        
        # Flip horizontally for a more intuitive selfie-view
        img = cv2.flip(img, 1)
        
        # Process frame and get hand landmarks
        img, hands = recognizer.process_frame(img)
        
        # Recognize gestures
        img, gesture = recognizer.recognize_gesture(img, hands)
        
        # Display the result
        cv2.imshow("Gesture Recognition", img)
        
        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()