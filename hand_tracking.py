import cv2
import mediapipe as mp
import time

class HandTracker:
    def __init__(self, static_mode=False, max_hands=2, detection_confidence=0.5, tracking_confidence=0.5):
        self.static_mode = static_mode
        self.max_hands = max_hands
        self.detection_conf = detection_confidence
        self.tracking_conf = tracking_confidence
        
        # Initialize MediaPipe Hands solution
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.static_mode,
            max_num_hands=self.max_hands,
            min_detection_confidence=self.detection_conf,
            min_tracking_confidence=self.tracking_conf
        )
        self.mp_draw = mp.solutions.drawing_utils
        
    def find_hands(self, img, draw=True):
        # Convert BGR image to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Process the image and find hands
        self.results = self.hands.process(img_rgb)
        
        # Draw hand landmarks if hands are detected and draw is True
        if self.results.multi_hand_landmarks:
            for hand_landmarks in self.results.multi_hand_landmarks:
                if draw:
                    self.mp_draw.draw_landmarks(
                        img, 
                        hand_landmarks, 
                        self.mp_hands.HAND_CONNECTIONS
                    )
        
        return img
    
    def find_position(self, img, hand_num=0, draw=True):
        landmark_list = []
        
        if self.results.multi_hand_landmarks:
            # Check if the requested hand exists
            if hand_num < len(self.results.multi_hand_landmarks):
                hand = self.results.multi_hand_landmarks[hand_num]
                
                for id, lm in enumerate(hand.landmark):
                    h, w, c = img.shape
                    # Convert normalized coordinates to pixel coordinates
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    landmark_list.append([id, cx, cy])
                    
                    # Draw circles at landmark positions if draw is True
                    if draw:
                        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
        
        return landmark_list

def main():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    # Initialize FPS calculation variables
    previous_time = 0
    current_time = 0
    
    # Create hand tracker
    tracker = HandTracker()
    
    while True:
        success, img = cap.read()
        if not success:
            print("Failed to get frame from camera")
            break
            
        # Find hands in the frame
        img = tracker.find_hands(img)
        
        # Find position of the first hand
        landmark_list = tracker.find_position(img)
        
        # If landmarks are found, print position of a specific landmark (e.g., index finger tip)
        if len(landmark_list) > 0:
            # Index finger tip is landmark 8
            print(f"Index finger tip: {landmark_list[8]}")
        
        # Calculate and display FPS
        current_time = time.time()
        fps = 1 / (current_time - previous_time) if (current_time - previous_time) > 0 else 0
        previous_time = current_time
        
        cv2.putText(img, f"FPS: {int(fps)}", (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)
        
        # Display the result
        cv2.imshow("Hand Tracking", img)
        
        # Exit if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()