import numpy as np
import mediapipe as mp
import time
import pyautogui  # Using pyautogui for mouse and keyboard
import cv2
import math
import urllib.request  # Import urllib
import urllib.error  # Import error handling for network issues
from urllib.parse import urlparse  # To get base URL
import socket  # For timeout error comparison if needed

# --- Configuration ---
frameR = 1 # Frame reduction edge margin for operational area (absolute pixels)
smoothening = 7  # Smoothing factor for cursor movement (higher = smoother but slower)
click_threshold = 40  # Distance between index and middle finger tip for click
press_debounce_duration = 0.5  # Min seconds between key presses (for gesture mode - if used)
toggle_debounce_duration = 1.0  # Min seconds between mode toggles
url = 'http://192.168.46.154/capture'  # <<< --- CHANGsE TO YOUR ESP32 IP --- >>>
stream_timeout = 2  # Seconds to wait for a frame before timing out
control_timeout = 1  # Shorter timeout for LED control commands (adjust as needed)


# --- Hand Detector Class (using mediapipe) ---
class handDetector():
    # Initialize hand detection model
    def __init__(self, mode=False, maxHands=1, modelComplexity=1, detectionCon=0.7, trackCon=0.6):
        self.mode = mode
        self.maxHands = maxHands
        self.modelComplex = modelComplexity
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        # Initialize MediaPipe Hands solution
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(self.mode, self.maxHands, self.modelComplex,
                                        self.detectionCon, self.trackCon)
        self.mpDraw = mp.solutions.drawing_utils  # Utility for drawing landmarks
        # Landmark IDs for fingertips
        self.tipIds = [4, 8, 12, 16, 20]
        self.lmList = []  # To store landmark positions

    # Find hands in an image and draw landmarks
    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert image to RGB for MediaPipe
        self.results = self.hands.process(imgRGB)  # Process the image to find hands
        # If hands are detected, draw landmarks and connections
        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        return img  # Return the image with drawn landmarks

    # Find the positions of landmarks for a specific hand
    def findPosition(self, img, handNo=0, draw=True):
        self.lmList = []  # Reset landmark list
        bbox = []  # Bounding box coordinates [xmin, ymin, xmax, ymax]
        # Check if hand landmarks are detected and the requested hand number exists
        if self.results.multi_hand_landmarks and len(self.results.multi_hand_landmarks) > handNo:
            myHand = self.results.multi_hand_landmarks[handNo]
            h, w, c = img.shape  # Get image dimensions
            xList = []  # List to store x coordinates
            yList = []  # List to store y coordinates
            # Iterate through each landmark in the detected hand
            for id, lm in enumerate(myHand.landmark):
                # Convert normalized coordinates (0.0-1.0) to pixel coordinates
                cx, cy = int(lm.x * w), int(lm.y * h)
                xList.append(cx)
                yList.append(cy)
                self.lmList.append([id, cx, cy])  # Store landmark ID and coordinates
            # Calculate bounding box if landmarks were found
            if xList and yList:
                xmin, xmax = min(xList), max(xList)
                ymin, ymax = min(yList), max(yList)
                bbox = xmin, ymin, xmax, ymax
            # Draw bounding box if requested
            if draw:
                cv2.rectangle(img, (bbox[0] - 20, bbox[1] - 20),
                              (bbox[2] + 20, bbox[3] + 20), (0, 255, 0), 2)
        return self.lmList, bbox  # Return landmark list and bounding box

    # Determine which fingers are raised
    def fingersUp(self):
        fingers = []  # List to store finger states (0=down, 1=up)
        # Check if landmark list is populated
        if not self.lmList:
            return [0, 0, 0, 0, 0]  # Return all down if no landmarks

        # Thumb: Check horizontal position relative to the knuckle
        # (Assumes a specific hand orientation, might need adjustment for left hand/different views)
        if len(self.lmList) > self.tipIds[0] and len(self.lmList) > self.tipIds[0] - 1:
            # For right hand view: thumb tip x < lower thumb joint x when open
            if self.lmList[self.tipIds[0]][1] < self.lmList[self.tipIds[0] - 1][1]:
                fingers.append(1)  # Thumb is up
            else:
                fingers.append(0)  # Thumb is down
        else:
            fingers.append(0)  # Append 0 if landmarks are missing

        # Other 4 Fingers: Check vertical position of tip relative to PIP joint
        for id in range(1, 5):
            if len(self.lmList) > self.tipIds[id] and len(self.lmList) > self.tipIds[id] - 2:
                # If fingertip Y coordinate is less than PIP joint Y coordinate, finger is up
                if self.lmList[self.tipIds[id]][2] < self.lmList[self.tipIds[id] - 2][2]:
                    fingers.append(1)
                else:
                    fingers.append(0)
            else:
                fingers.append(0)  # Append 0 if landmarks are missing

        # Ensure list always has 5 elements
        while len(fingers) < 5:
            fingers.append(0)

        return fingers[:5]  # Return the state of the 5 fingers

    # Calculate distance between two landmarks
    def findDistance(self, p1_id, p2_id, img, draw=True, r=10, t=3):
        lineInfo = [0, 0, 0, 0, 0, 0]  # [x1, y1, x2, y2, cx, cy]
        length = 0
        # Check if both landmark IDs exist in the list
        if len(self.lmList) > max(p1_id, p2_id):
            # Get coordinates of the two points
            x1, y1 = self.lmList[p1_id][1], self.lmList[p1_id][2]
            x2, y2 = self.lmList[p2_id][1], self.lmList[p2_id][2]
            # Calculate center point
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            # Draw visual elements if requested
            if draw:
                cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), t)  # Draw line between points
                cv2.circle(img, (x1, y1), r, (255, 0, 255), cv2.FILLED)  # Circle at point 1
                cv2.circle(img, (x2, y2), r, (255, 0, 255), cv2.FILLED)  # Circle at point 2
                cv2.circle(img, (cx, cy), r, (0, 0, 255), cv2.FILLED)  # Circle at center
            # Calculate Euclidean distance
            length = math.hypot(x2 - x1, y2 - y1)
            lineInfo = [x1, y1, x2, y2, cx, cy]  # Store line information
        return length, img, lineInfo  # Return distance, modified image, and line info


# --- Initialization ---
pTime = 0  # Previous time for FPS calculation
plocX, plocY = 0, 0  # Previous cursor location
clocX, clocY = 0, 0  # Current cursor location

print(f"Attempting to connect to stream: {url}")

# --- Get Base URL for control commands ---
try:
    parsed_url = urlparse(url)
    # Construct base URL (e.g., http://192.168.1.100)
    esp32_base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"
    print(f"ESP32 Base URL for commands: {esp32_base_url}")
except Exception as e:
    print(f"Error parsing URL '{url}': {e}. Exiting.")
    exit()

detector = handDetector(maxHands=1)  # Initialize hand detector for one hand
wScr, hScr = pyautogui.size()  # Get screen dimensions
print(f"Screen Size: {wScr} x {hScr}")
pyautogui.FAILSAFE = True  # Enable PyAutoGUI failsafe (move mouse to corner to stop)

# --- State Variables ---
cursor_mode_on = False  # Start with cursor mode OFF
last_press_time = 0  # Timestamp of last key press (if gesture mode uses keys)
last_toggle_time = 0  # Timestamp of last mode toggle
last_action_description = "Initializing..."  # String for display on screen
consecutive_failures = 0  # Counter for consecutive stream errors
max_failures_before_exit = 15  # Exit after N consecutive failures
last_sent_intensity = -1  # Track last sent LED intensity (-1 forces initial update)


# --- Helper function to send LED INTENSITY command ---
def set_esp32_led_intensity(intensity_value):
    """Sends command to ESP32 to set LED intensity (0-255)."""
    global last_sent_intensity  # Allow modification of global state

    # Clamp intensity value to the valid range 0-255
    intensity_value = max(0, min(255, int(intensity_value)))

    # Construct the URL for the command
    led_url = f"{esp32_base_url}/led/intensity?val={intensity_value}"
    try:
        print(f"Sending command: {led_url}")
        # Send the HTTP GET request with a timeout
        with urllib.request.urlopen(led_url, timeout=control_timeout) as response:
            # Check if the request was successful (HTTP status 200)
            if response.status == 200:
                response_text = response.read().decode('utf-8')  # Read response from ESP32
                print(f"LED Intensity command successful ({intensity_value}). ESP Response: '{response_text}'")
                last_sent_intensity = intensity_value  # Update state ONLY on success
                return True
            else:
                # Log failure if status code is not 200
                print(f"LED Intensity command failed ({intensity_value}) with HTTP status: {response.status}")
                return False
    # Handle potential network errors (URL error, socket timeout, general timeout)
    except (urllib.error.URLError, socket.timeout, TimeoutError) as e:
        print(f"Error sending LED intensity command ({intensity_value}): {type(e).__name__} - {e}")
        return False
    # Handle any other unexpected exceptions
    except Exception as e:
        print(f"Unexpected error sending LED intensity command ({intensity_value}): {type(e).__name__} - {e}")
        return False


# --- Initial LED State ---
print("Setting initial LED state to OFF (Intensity 0)...")
set_esp32_led_intensity(0)  # Turn LED off at the start

# --- Main Loop ---
while True:
    try:
        img = None  # Initialize image variable for the current frame
        # --- Capture Frame using urllib ---
        # Open the stream URL with a timeout
        img_resp = urllib.request.urlopen(url, timeout=stream_timeout)
        # Read the image data as a byte array
        img_np = np.array(bytearray(img_resp.read()), dtype=np.uint8)
        # Decode the byte array into an OpenCV image
        img = cv2.imdecode(img_np, -1)  # -1 loads the image as is (color)
        # Check if image decoding was successful
        if img is None:
            raise ValueError("Failed to decode image from stream")

        # Reset failure counter on successful frame grab
        consecutive_failures = 0

        # Get actual camera frame dimensions
        hCam_actual, wCam_actual, _ = img.shape

        # Flip the image horizontally for a more natural mirror effect
        img = cv2.flip(img, 1)

        # 1. Find Hand Landmarks
        img = detector.findHands(img, draw=True)  # Find hands and draw landmarks
        lmList, bbox = detector.findPosition(img, draw=False)  # Get landmark positions

        fingers = [0, 0, 0, 0, 0]  # Default finger state (all down)
        current_time = time.time()  # Get current time for debounce checks

        # 2. Process if a hand is detected (lmList is not empty)
        if len(lmList) != 0:
            fingers = detector.fingersUp()  # Determine which fingers are up
            num_fingers_up = sum(fingers)  # Count total fingers up

            # --- Gesture Detection & Action ---

            # A. Check for HIGH FIVE (Toggle Mode) - Prioritize this check
            is_high_five = (fingers == [1, 1, 1, 1, 1])

            # Check if high five gesture is detected and debounce time has passed
            if is_high_five and (current_time - last_toggle_time > toggle_debounce_duration):
                # ----- STATE CHANGE LOGIC -----
                new_mode_state = not cursor_mode_on  # Calculate the new mode state

                # Determine target LED intensity based on the new mode
                target_intensity = 255 if new_mode_state else 0  # ON for cursor mode, OFF otherwise

                # Attempt to set the LED intensity on the ESP32
                if set_esp32_led_intensity(target_intensity):  # Only update local state if command succeeds
                    cursor_mode_on = new_mode_state  # Update the local mode state
                    last_toggle_time = current_time  # Reset the toggle debounce timer
                    last_action_description = f"Mode Toggled: {'CURSOR ON' if cursor_mode_on else 'GESTURE/LED'}"
                    print(f"--- Mode {'ENABLED' if cursor_mode_on else 'DISABLED'} ---")
                    # If turning cursor mode OFF, the logic below will handle setting intensity based on fingers
                else:
                    # Log failure if LED command failed
                    last_action_description = "Mode Toggle FAILED (LED Comm Error)"
                    print("--- MODE TOGGLE FAILED (Could not set LED) ---")

                time.sleep(0.1)  # Small pause after toggle attempt to avoid immediate re-triggering

            # B. Execute based on Mode (only if toggle didn't just happen)
            elif (current_time - last_toggle_time > 0.2):  # Small buffer after toggle
                # B.1 CURSOR MODE ON - Mouse Control
                if cursor_mode_on:
                    last_action_description = "Cursor Mode Active"

                    # Ensure LED is ON (intensity 255) if it wasn't set correctly during toggle or due to error
                    if last_sent_intensity != 255:
                        print("Correcting LED state for Cursor Mode ON...")
                        set_esp32_led_intensity(255)

                    # Check if index finger tip landmark (ID 8) exists
                    if len(lmList) > 8:
                        x1, y1 = lmList[8][1:]  # Get coordinates of index finger tip

                        # Moving Mode: Only Index finger is up [Thumb, Index, Middle, Ring, Pinky]
                        if fingers == [0, 1, 0, 0, 0]:
                            last_action_description = "Cursor: Moving"
                            # Map hand position (x1, y1) within the operational area (frameR margins) to screen coordinates
                            x3 = np.interp(x1, (frameR, wCam_actual - frameR), (0, wScr))
                            y3 = np.interp(y1, (frameR, hCam_actual - frameR), (0, hScr))

                            # Apply smoothening to the cursor movement
                            clocX = plocX + (x3 - plocX) / smoothening
                            clocY = plocY + (y3 - plocY) / smoothening

                            # Clamp coordinates to stay within screen bounds
                            move_x = max(0, min(wScr - 1, int(clocX)))
                            move_y = max(0, min(hScr - 1, int(clocY)))

                            # Move the mouse cursor
                            try:
                                pyautogui.moveTo(move_x, move_y)
                            except pyautogui.FailSafeException:
                                print("FailSafe triggered! Exiting.")
                                break  # Exit if failsafe triggered

                            # Draw a circle at the index finger tip for visual feedback
                            cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
                            # Update previous location for next smoothening calculation
                            plocX, plocY = clocX, clocY

                        # Clicking Mode: Index and Middle fingers are up
                        elif fingers == [0, 1, 1, 0, 0] and len(lmList) > 12:
                            # Check if middle finger tip (ID 12) exists
                            last_action_description = "Cursor: Checking Click"
                            # Calculate distance between index (8) and middle (12) finger tips
                            length, img, lineInfo = detector.findDistance(8, 12, img, r=8, t=2)

                            # If distance is below threshold, perform a click
                            if length < click_threshold:
                                # Draw a green circle at the midpoint if clicking
                                if len(lineInfo) >= 6 and lineInfo[4] != 0 and lineInfo[5] != 0:
                                    cv2.circle(img, (lineInfo[4], lineInfo[5]), 10, (0, 255, 0), cv2.FILLED)
                                try:
                                    # Perform mouse click
                                    pyautogui.click()
                                    last_action_description = "Cursor: CLICKED"
                                    print("--- CLICK ---")
                                    time.sleep(0.2)  # Short pause after click to prevent multiple clicks
                                except pyautogui.FailSafeException:
                                    print("FailSafe triggered! Exiting.")
                                    break

                # B.2 CURSOR MODE OFF - LED Intensity Control based on finger count
                else:
                    # Map finger count (0-4) to LED intensity levels
                    target_intensity = 0  # Default to OFF (0 fingers or fist)
                    if num_fingers_up == 1: target_intensity = 64  # Low
                    elif num_fingers_up == 2: target_intensity = 128  # Medium
                    elif num_fingers_up == 3: target_intensity = 192  # High
                    elif num_fingers_up == 4: target_intensity = 255  # Max
                    # Note: 5 fingers (high five) is handled by the toggle logic above.

                    # Only send update command if target intensity is different from the last *successfully* sent intensity
                    if target_intensity != last_sent_intensity:
                        print(f"Detected {num_fingers_up} fingers, setting intensity to {target_intensity}")
                        # Attempt to set the new intensity
                        if set_esp32_led_intensity(target_intensity):
                            # Update description on success
                            last_action_description = f"LED Intensity: {target_intensity} ({num_fingers_up} fingers)"
                        else:
                            # Update description on failure
                            last_action_description = f"LED Set FAIL ({target_intensity})"
                    else:
                        # Keep description showing current state even if no command was sent
                        last_action_description = f"LED Intensity: {last_sent_intensity} ({num_fingers_up} fingers)"

                    # --- Optional: Keep Key Press Gestures? ---
                    # (This section is commented out but shows how you could add key presses
                    # in gesture mode alongside LED control if needed)
                    if (current_time - last_press_time > press_debounce_duration):
                        action_taken = False
                        key_to_press = None
                    
                        # Example: Thumb up = 'down' arrow key
                        if fingers == [1, 0, 0, 0, 0]: key_to_press = 'down'
                        # Example: Thumb and Pinky up = 'e' key
                        elif fingers == [1, 0, 0, 0, 1]: key_to_press = 'e'
                    
                        if key_to_press:
                            try:
                                pyautogui.press(key_to_press)
                                action_taken = True
                                last_action_description += f" + Pressed '{key_to_press}'" # Append to description
                                print(f"--- Pressed '{key_to_press}' (Gesture Mode) ---")
                            except pyautogui.FailSafeException:
                                print("FailSafe triggered! Exiting."); break
                    
                        if action_taken:
                            last_press_time = current_time # Reset debounce timer for key presses
                    # --- End Optional Key Press Section ---

        else:
            # No hand detected in the frame
            last_action_description = "No Hand Detected"
            # Optional: Turn LED off if no hand is detected?
            # If desired, add a check here: if last_sent_intensity != 0: set_esp32_led_intensity(0)
            # Currently, it leaves the LED at its last state if hand disappears.

        # --- Display Information on Screen ---
        # Draw rectangle indicating the operational area
        cv2.rectangle(img, (frameR, frameR), (wCam_actual - frameR, hCam_actual - frameR),
                      (255, 0, 255), 2)

        # Calculate and display FPS
        cTime = time.time()
        fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

        # Display current mode (Cursor or Gesture/LED)
        mode_text = f"MODE: {'CURSOR' if cursor_mode_on else 'GESTURE/LED'}"
        mode_color = (0, 255, 0) if cursor_mode_on else (0, 0, 255)  # Green for ON, Red for OFF
        cv2.putText(img, mode_text, (20, hCam_actual - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, mode_color, 2)

        # Display the last action or current state description
        cv2.putText(img, f"Action: {last_action_description}", (20, hCam_actual - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2)

        # Show the processed image in a window
        cv2.imshow("Gesture Control", img)

    # --- Error Handling for Stream/Image Processing ---
    except (urllib.error.URLError, socket.timeout, TimeoutError) as e:  # Catch network/timeout errors
        consecutive_failures += 1
        print(f"Stream connection/timeout error: {type(e).__name__} - {e} (Attempt {consecutive_failures}/{max_failures_before_exit})")
        last_action_description = "Stream Connection Error"
        # Try to turn LED off after several consecutive failures
        if consecutive_failures > 3 and last_sent_intensity != 0:
            print("Attempting to turn LED off due to connection issues...")
            set_esp32_led_intensity(0)  # Attempt to turn off LED
        time.sleep(1.0)  # Wait before retrying connection

    except ValueError as e:  # Catch errors like failed image decoding
        consecutive_failures += 1
        print(f"Frame processing error: {e} (Attempt {consecutive_failures}/{max_failures_before_exit})")
        last_action_description = "Frame Decode/Value Error"
        time.sleep(0.5)  # Shorter wait for processing errors

    except Exception as e:  # Catch any other unexpected errors
        consecutive_failures += 1
        print(f"An unexpected error occurred: {type(e).__name__} - {e} (Attempt {consecutive_failures}/{max_failures_before_exit})")
        # Specifically check if it's the PyAutoGUI FailSafe exception
        if "FailSafeException" in str(type(e)):
            print("PyAutoGUI FailSafe triggered by error. Exiting.")
            break  # Exit loop immediately if failsafe was triggered
        last_action_description = f"Error: {type(e).__name__}"
        time.sleep(0.5)

    # Check if maximum consecutive failures exceeded
    if consecutive_failures >= max_failures_before_exit:
        print(f"Exceeded maximum ({max_failures_before_exit}) consecutive failures. Exiting.")
        break  # Exit main loop

    # --- Exit Key ---
    # Check for key press, exit if ESC (ASCII 27) is pressed
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        print("Escape key pressed. Exiting.")
        break  # Exit main loop


# --- Cleanup ---
print("Closing application and turning off LED...")
set_esp32_led_intensity(0)  # Ensure LED is OFF on exit
cv2.destroyAllWindows()  # Close OpenCV windows
print("Done.")