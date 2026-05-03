import cv2
import mediapipe as mp
import numpy as np
import time
import math

class VirtualInterface:
    def __init__(self):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # UI parameters
        self.buttons = [
            {"id": 0, "text": "Home", "pos": (50, 100), "size": (100, 50), "color": (0, 255, 0), "active": False},
            {"id": 1, "text": "Back", "pos": (180, 100), "size": (100, 50), "color": (0, 0, 255), "active": False},
            {"id": 2, "text": "Menu", "pos": (310, 100), "size": (100, 50), "color": (255, 0, 0), "active": False},
            {"id": 3, "text": "Help", "pos": (440, 100), "size": (100, 50), "color": (255, 255, 0), "active": False}
        ]
        
        # Gesture parameters
        self.index_finger_up = False
        self.pointer_pos = (0, 0)
        self.selecting = False
        self.last_selection_time = 0
        self.selection_cooldown = 1.0  # seconds
        
        # Status messages
        self.status_message = ""
        self.status_time = 0
        self.status_duration = 2.0  # seconds
        
    def process_frame(self, img):
        h, w, c = img.shape
        
        # Convert to RGB for MediaPipe
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.hands.process(img_rgb)
        
        # Reset index finger status
        self.index_finger_up = False
        
        # Process hand landmarks if detected
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw hand landmarks
                self.mp_draw.draw_landmarks(img, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                
                # Check if index finger is up and thumb is down (pointing gesture)
                index_tip = hand_landmarks.landmark[8]
                index_pip = hand_landmarks.landmark[6]  # Second joint of index finger
                thumb_tip = hand_landmarks.landmark[4]
                thumb_pip = hand_landmarks.landmark[3]  # Second joint of thumb
                
                # Check if index finger is up
                if index_tip.y < index_pip.y:
                    self.index_finger_up = True
                    # Convert normalized coordinates to pixel coordinates
                    self.pointer_pos = (int(index_tip.x * w), int(index_tip.y * h))
                
                # Check for pinch gesture (thumb and index finger close)
                distance = math.sqrt((index_tip.x - thumb_tip.x)**2 + (index_tip.y - thumb_tip.y)**2)
                if distance < 0.05:  # Threshold for pinch
                    current_time = time.time()
                    if current_time - self.last_selection_time > self.selection_cooldown:
                        self.selecting = True
                        self.last_selection_time = current_time
                    else:
                        self.selecting = False
                else:
                    self.selecting = False
        
        return img
    
    def draw_interface(self, img):
        # Draw buttons
        for button in self.buttons:
            x, y = button["pos"]
            w, h = button["size"]
            color = button["color"]
            
            # Check if pointer is over button
            if self.index_finger_up:
                if x <= self.pointer_pos[0] <= x + w and y <= self.pointer_pos[1] <= y + h:
                    # Highlight button
                    cv2.rectangle(img, (x-5, y-5), (x+w+5, y+h+5), (255, 255, 255), 2)
                    button["active"] = True
                    
                    # If selecting, trigger button action
                    if self.selecting:
                        self.trigger_button(button["id"])
                else:
                    button["active"] = False
            
            # Draw button
            cv2.rectangle(img, (x, y), (x+w, y+h), color, cv2.FILLED)
            cv2.putText(img, button["text"], (x+10, y+30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw pointer if index finger is up
        if self.index_finger_up:
            cv2.circle(img, self.pointer_pos, 10, (255, 0, 255), cv2.FILLED)
            
        # Display status message if active
        if time.time() - self.status_time < self.status_duration and self.status_message:
            cv2.putText(img, self.status_message, (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        return img
    
    def trigger_button(self, button_id):
        """Handle button click actions"""
        button_actions = {
            0: "Home Screen Activated",
            1: "Going Back",
            2: "Menu Opened",
            3: "Help Screen Displayed"
        }
        
        self.status_message = button_actions.get(button_id, "Button Pressed")
        self.status_time = time.time()
    
    def run(self, cap):
        while True:
            success, img = cap.read()
            if not success:
                print("Failed to get frame from camera")
                break
            
            # Flip horizontally for selfie view
            img = cv2.flip(img, 1)
            
            # Process frame for hand detection
            img = self.process_frame(img)
            
            # Draw virtual interface
            img = self.draw_interface(img)
            
            # Show instructions
            cv2.putText(img, "Point at buttons with index finger", (10, 400), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(img, "Pinch to select", (10, 430), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Display the result
            cv2.imshow("Virtual Interface", img)
            
            # Press 'q' to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    cap = cv2.VideoCapture(0)
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    interface = VirtualInterface()
    interface.run(cap)

if __name__ == "__main__":
    main()