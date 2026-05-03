import cv2
import mediapipe as mp
import numpy as np
import time
import math

class VirtualKeyboard:
    def __init__(self):
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Keyboard layout
        self.keys = [
            ['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P'],
            ['A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L', ';'],
            ['Z', 'X', 'C', 'V', 'B', 'N', 'M', ',', '.', '/'],
            ['Space', 'Backspace', 'Enter']  # Special keys
        ]
        
        # Keyboard dimensions
        self.keyboard_x = 50
        self.keyboard_y = 200
        self.key_size = 50
        self.key_spacing = 5
        self.special_key_size = (self.key_size * 3) + (self.key_spacing * 2)
        
        # Typing parameters
        self.typed_text = ""
        self.index_tip_pos = (0, 0)
        self.selecting = False
        self.last_key_press_time = 0
        self.key_press_cooldown = 0.5  # seconds
        self.last_key_pressed = None
        
    def create_keyboard_layout(self):
        """Create keyboard key coordinates and dimensions"""
        self.key_positions = []
        
        for row_idx, row in enumerate(self.keys):
            row_positions = []
            for key_idx, key in enumerate(row):
                if row_idx == 3:  # Special keys row
                    if key_idx == 0:  # Space
                        x = self.keyboard_x
                    elif key_idx == 1:  # Backspace
                        x = self.keyboard_x + self.special_key_size + self.key_spacing
                    else:  # Enter
                        x = self.keyboard_x + (2 * self.special_key_size) + (2 * self.key_spacing)
                    
                    y = self.keyboard_y + row_idx * (self.key_size + self.key_spacing)
                    width = self.special_key_size
                    height = self.key_size
                else:  # Regular letter keys
                    x = self.keyboard_x + key_idx * (self.key_size + self.key_spacing)
                    y = self.keyboard_y + row_idx * (self.key_size + self.key_spacing)
                    width = self.key_size
                    height = self.key_size
                
                row_positions.append({
                    "key": key,
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height,
                    "active": False
                })
            self.key_positions.append(row_positions)
    
    def process_frame(self, img):
        h, w, c = img.shape
        
        # Convert to RGB for MediaPipe
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.hands.process(img_rgb)
        
        # Reset selection state
        self.selecting = False
        
        # Process hand landmarks if detected
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw hand landmarks
                self.mp_draw.draw_landmarks(img, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                
                # Get index finger tip position
                index_tip = hand_landmarks.landmark[8]
                self.index_tip_pos = (int(index_tip.x * w), int(index_tip.y * h))
                
                # Get thumb tip position
                thumb_tip = hand_landmarks.landmark[4]
                thumb_pos = (int(thumb_tip.x * w), int(thumb_tip.y * h))
                
                # Check for pinch gesture (select)
                distance = math.sqrt((thumb_pos[0] - self.index_tip_pos[0])**2 + 
                                   (thumb_pos[1] - self.index_tip_pos[1])**2)
                if distance < 40:  # Threshold for pinch
                    self.selecting = True
                else:
                    self.selecting = False
                
                # Draw pointer at index finger tip
                cv2.circle(img, self.index_tip_pos, 10, (255, 0, 255), cv2.FILLED)
        
        return img
    
    def draw_keyboard(self, img):
        # Create text box for typed text
        cv2.rectangle(img, (self.keyboard_x, 100), 
                     (self.keyboard_x + 10 * (self.key_size + self.key_spacing) - self.key_spacing, 170),
                     (0, 0, 0), cv2.FILLED)
        cv2.rectangle(img, (self.keyboard_x, 100), 
                     (self.keyboard_x + 10 * (self.key_size + self.key_spacing) - self.key_spacing, 170),
                     (255, 255, 255), 2)
        
        # Display typed text
        cv2.putText(img, self.typed_text[-30:], (self.keyboard_x + 10, 140), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Draw keyboard keys and handle interactions
        for row in self.key_positions:
            for key_data in row:
                key_color = (100, 100, 100)  # Default key color
                
                # Check if index finger is over key
                if (key_data["x"] <= self.index_tip_pos[0] <= key_data["x"] + key_data["width"] and
                    key_data["y"] <= self.index_tip_pos[1] <= key_data["y"] + key_data["height"]):
                    
                    # Highlight key
                    key_color = (150, 150, 150)
                    key_data["active"] = True
                    
                    # If selecting, trigger key press
                    if self.selecting:
                        current_time = time.time()
                        if (current_time - self.last_key_press_time > self.key_press_cooldown or 
                            self.last_key_pressed != key_data["key"]):
                            self.handle_key_press(key_data["key"])
                            self.last_key_press_time = current_time
                            self.last_key_pressed = key_data["key"]
                            key_color = (200, 200, 200)  # Pressed key color
                else:
                    key_data["active"] = False
                
                # Draw key
                cv2.rectangle(img, (key_data["x"], key_data["y"]), 
                             (key_data["x"] + key_data["width"], key_data["y"] + key_data["height"]),
                             key_color, cv2.FILLED)
                cv2.rectangle(img, (key_data["x"], key_data["y"]), 
                             (key_data["x"] + key_data["width"], key_data["y"] + key_data["height"]),
                             (50, 50, 50), 2)
                
                # Calculate text position
                text_x = key_data["x"] + key_data["width"] // 2 - 10
                text_y = key_data["y"] + key_data["height"] // 2 + 10
                
                # Display key text
                if key_data["key"] == "Space":
                    cv2.putText(img, "Space", (text_x - 20, text_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                elif key_data["key"] == "Backspace":
                    cv2.putText(img, "Back", (text_x - 15, text_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                elif key_data["key"] == "Enter":
                    cv2.putText(img, "Enter", (text_x - 15, text_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                else:
                    cv2.putText(img, key_data["key"], (text_x, text_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return img
    
    def handle_key_press(self, key):
        """Handle key presses"""
        if key == "Space":
            self.typed_text += " "
        elif key == "Backspace":
            self.typed_text = self.typed_text[:-1]
        elif key == "Enter":
            self.typed_text += "\n"
        else:
            self.typed_text += key
    
    def run(self, cap):
        # Create keyboard layout
        self.create_keyboard_layout()
        
        while True:
            success, img = cap.read()
            if not success:
                print("Failed to get frame from camera")
                break
            
            # Flip horizontally for selfie view
            img = cv2.flip(img, 1)
            
            # Process frame for hand detection
            img = self.process_frame(img)
            
            # Draw virtual keyboard
            img = self.draw_keyboard(img)
            
            # Show instructions
            cv2.putText(img, "Point at keys with index finger", (self.keyboard_x, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(img, "Pinch to type", (self.keyboard_x, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Display the result
            cv2.imshow("Virtual Keyboard", img)
            
            # Press 'q' to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    cap = cv2.VideoCapture(0)
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    keyboard = VirtualKeyboard()
    keyboard.run(cap)

if __name__ == "__main__":
    main()