import cv2
import numpy as np
import os
import time
import torch
from ultralytics import YOLO
from pid_controller import PIDController

# --- Configuration ---
VIDEO_FILE = "geese.mp4"
# YOLO-World performs better when given "competing" classes. It forces the AI to strictly differentiate.
# The first item (index 0) will be our actual target, the rest act as negative filters.
# IMPORTANT: Never include broader categories (like "bird") alongside specific ones (like "goose") or the AI will give the object the broader label and it will be filtered out.
TARGET_CLASSES = ["goose", "duck", "swan"]
MAX_ZOOM = 1.5 # Max allowed zoom to avoid extreme pixelation

# --- UI Helper Functions ---
def draw_target_bracket(img, x1, y1, x2, y2, color, thickness=2, length=20):
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness, cv2.LINE_AA)

def draw_hud_text(img, text, pos, color=(0, 255, 0), font_scale=0.6, thickness=1):
    x, y = pos
    font = cv2.FONT_HERSHEY_SIMPLEX
    (txt_w, txt_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
    cv2.rectangle(img, (x, y - txt_h - 10), (x + txt_w + 10, y + 5), (15, 15, 15), -1)
    cv2.rectangle(img, (x, y - txt_h - 10), (x + txt_w + 10, y + 5), color, 1, cv2.LINE_AA)
    cv2.putText(img, text, (x + 5, y), font, font_scale, color, thickness, cv2.LINE_AA)

def draw_modern_crosshair(img, center, color=(255, 255, 0), radius=30):
    cx, cy = center
    cv2.circle(img, center, radius, color, 1, cv2.LINE_AA)
    cv2.circle(img, center, radius + 10, color, 1, cv2.LINE_AA)
    cv2.line(img, (cx - radius - 20, cy), (cx - radius - 5, cy), color, 2, cv2.LINE_AA)
    cv2.line(img, (cx + radius + 5, cy), (cx + radius + 20, cy), color, 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy - radius - 20), (cx, cy - radius - 5), color, 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy + radius + 5), (cx, cy + radius + 20), color, 2, cv2.LINE_AA)
    cv2.circle(img, center, 3, color, -1, cv2.LINE_AA)

# --- Mock Hardware Classes ---
class MockTurret:
    def __init__(self, screen_width, screen_height):
        # We start the turret (crosshair) exactly in the center of the screen
        self.x = screen_width / 2
        self.y = screen_height / 2
        self.width = screen_width
        self.height = screen_height

    def move(self, dx, dy):
        """Move the turret by dx, dy coordinates (simulating motor steps)."""
        self.x += dx
        self.y += dy
        
        # Clamp coordinates to screen bounds
        self.x = np.clip(self.x, 0, self.width)
        self.y = np.clip(self.y, 0, self.height)

def main():
    # --- GPU / CPU Device Selection ---
    if torch.cuda.is_available():
        device = "cuda:0"
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[GPU] CUDA available! Using: {gpu_name}")
    else:
        device = "cpu"
        gpu_name = "CPU"
        print("[CPU] CUDA not available. Running on CPU (slow).")

    print("Loading YOLO-World model (Zero-Shot Detection)...")
    # yolov8l-world.pt is the large, more compute-intensive open-vocabulary model
    model = YOLO("yolov8l-world.pt")
    model.set_classes(TARGET_CLASSES)
    
    # Initialize Camera
    if os.path.exists(VIDEO_FILE):
        print(f"Opening video file: {VIDEO_FILE}")
        cap = cv2.VideoCapture(VIDEO_FILE)
    else:
        print(f"'{VIDEO_FILE}' not found. Opening live webcam (0)...")
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open video source.")
        return

    # Try setting up hardware zoom (Option 1)
    hardware_zoom_supported = False
    default_hw_zoom = 0.0
    if not os.path.exists(VIDEO_FILE):
        # We are using webcam, let's check if hardware zoom is supported
        default_hw_zoom = cap.get(cv2.CAP_PROP_ZOOM)
        if default_hw_zoom != -1.0 and default_hw_zoom != 0.0:
            hardware_zoom_supported = True
            print(f"Hardware zoom detected. Default value: {default_hw_zoom}")
        else:
            print("Hardware zoom not supported or not detectable. Using digital fallback.")

    # Read the first frame to get screen dimensions
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read from video source. If using webcam, check permissions.")
        return
        
    height, width, _ = frame.shape
    screen_area = width * height

    # --- FPS Throttle: play video at its native speed regardless of GPU inference speed ---
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0 or video_fps > 240:
        video_fps = 30.0
    target_frame_time = 1.0 / video_fps
    print(f"Video FPS: {video_fps:.1f} — throttling loop to match.")

    # Initialize our mock hardware
    turret = MockTurret(width, height)

    # Initialize PID controllers for Pan (X) and Tilt (Y).
    # With FPS now fixed at video_fps, steps per second = output_limit * video_fps.
    # ±8 px/frame @ 30fps = ±240 px/s max slew rate — smooth but still responsive.
    pid_pan = PIDController(kp=0.06, ki=0.0, kd=0.012, setpoint=0, output_limits=(-8, 8))
    pid_tilt = PIDController(kp=0.06, ki=0.0, kd=0.012, setpoint=0, output_limits=(-8, 8))

    # Add smoothing for zoom so it doesn't snap abruptly
    current_zoom = 1.0

    # EMA-smoothed target position fed to PID (reduces YOLO bounding-box jitter).
    # Alpha 0.25: heavily favours the running average — quick enough to track motion,
    # slow enough to ignore single-frame wobble.
    EMA_ALPHA = 0.25
    ema_bird_x = None
    ema_bird_y = None

    # --- Target Lock State (active-time-based) ---
    # locked_target      : (cx, cy, x1, y1, x2, y2) of the currently locked goose
    # lock_active_duration: accumulated seconds the locked target has been *actively detected*
    #                       Timer PAUSES when YOLO can't find the target, so 3 sec = 3 sec seen.
    # LOCK_DURATION      : active tracking seconds before rotating to next target
    # LOCK_TOLERANCE     : px radius to re-match the same goose next frame
    # LOCK_GRACE_FRAMES  : consecutive missed frames before releasing lock (goose left frame)
    locked_target = None
    lock_active_duration = 0.0
    lock_lost_frames = 0
    last_frame_time = time.time()
    LOCK_DURATION = 3.0       # active-detection seconds per target
    LOCK_TOLERANCE = 120      # px — max distance to still match to locked target
    LOCK_GRACE_FRAMES = 15    # ~0.5 s at 30fps before we give up on a missing goose

    print("Starting simulation loop. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            # If video ends, loop back to start
            if os.path.exists(VIDEO_FILE):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                break
                
        # --- 1. AI Detection ---
        # Run YOLO on the frame, looking for our defined TARGET_CLASSES. 
        # Lower confidence allows us to find the whole flock.
        results = model(frame, conf=0.10, verbose=False, device=device)
        
        # Process results
        best_target = None
        max_conf = 0.0
        all_targets = []

        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Bounding box coordinates [x1, y1, x2, y2]
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])

                # STRICT FILTERING: Only target Class 0 ("goose")
                if cls != 0:
                    continue

                # Calculate target point (focus on the head, upper 20% of the box)
                center_x = (x1 + x2) / 2
                head_y = y1 + (y2 - y1) * 0.2

                # Add to our list of flock members
                all_targets.append((center_x, head_y, x1, y1, x2, y2, conf))

        # --- Target Lock Logic (active-time-based) ---
        now = time.time()
        frame_dt = now - last_frame_time   # real elapsed time since previous frame
        last_frame_time = now

        # Step 1: Refresh the locked target position by finding the CLOSEST detection
        # to where the target was last seen. Uses closest-match (not first-match) so
        # YOLO's variable detection order can't accidentally jump the lock in a dense flock.
        lock_found_this_frame = False
        if locked_target is not None:
            lx, ly = locked_target[0], locked_target[1]
            best_match = None
            best_match_dist = float('inf')
            for t in all_targets:
                d = np.hypot(t[0] - lx, t[1] - ly)
                if d < LOCK_TOLERANCE and d < best_match_dist:
                    best_match_dist = d
                    best_match = t
            if best_match is not None:
                # Found the same goose — slide lock to updated position
                locked_target = (best_match[0], best_match[1], best_match[2],
                                 best_match[3], best_match[4], best_match[5])
                max_conf = best_match[6]
                lock_found_this_frame = True
                lock_lost_frames = 0                     # reset the gone-AWOL counter
                # Only accumulate active tracking time while the goose is visible.
                # Timer PAUSES on frames where YOLO misses the target.
                lock_active_duration += frame_dt
            else:
                lock_lost_frames += 1                    # missed this frame

        # Step 1.5: Grace period — if the locked target has been missing for too many
        # consecutive frames it has probably left the frame. Release the lock so we
        # re-acquire a goose that is actually still visible.
        if locked_target is not None and lock_lost_frames >= LOCK_GRACE_FRAMES:
            locked_target = None
            lock_active_duration = 0.0
            lock_lost_frames = 0
            ema_bird_x = None
            ema_bird_y = None

        # Step 2: Check if ACTIVE tracking duration has reached the dwell limit
        lock_expired = (locked_target is not None and
                        lock_active_duration >= LOCK_DURATION)

        if lock_expired or locked_target is None:
            if all_targets:
                if lock_expired and locked_target is not None:
                    # Exclude the just-finished goose so we deliberately move to a new one
                    lx, ly = locked_target[0], locked_target[1]
                    candidates = [t for t in all_targets
                                  if np.hypot(t[0] - lx, t[1] - ly) >= LOCK_TOLERANCE]
                    pool = candidates if candidates else all_targets  # fallback: only 1 goose
                else:
                    pool = all_targets

                # Acquire the closest available goose to the turret
                next_t = min(pool, key=lambda t: np.hypot(t[0] - turret.x, t[1] - turret.y))
                locked_target = (next_t[0], next_t[1], next_t[2], next_t[3], next_t[4], next_t[5])
                max_conf = next_t[6]
                lock_active_duration = 0.0   # reset counter for new target
                ema_bird_x = None            # reset EMA so we don't inherit stale position
                ema_bird_y = None
            else:
                locked_target = None
                lock_active_duration = 0.0
                ema_bird_x = None
                ema_bird_y = None

        # Remaining active-tracking time on the current lock
        lock_remaining = max(0.0, LOCK_DURATION - lock_active_duration)

        best_target = locked_target
                
        # --- 2. Tracking Logic & Turret Control ---
        target_zoom = 1.0
        
        if best_target is not None:
            bird_x, bird_y, b_x1, b_y1, b_x2, b_y2 = best_target
            
            # Calculate required zoom to make goose ~15% of the screen area
            goose_w = max(b_x2 - b_x1, 1)
            goose_h = max(b_y2 - b_y1, 1)
            goose_area = goose_w * goose_h
            
            # Target size: 15% of screen
            # z^2 = (0.15 * screen_area) / goose_area
            zoom_delta = np.sqrt((0.15 * screen_area) / goose_area)
            
            if hardware_zoom_supported:
                # If using hardware zoom, the frame is already zoomed, so zoom_delta acts as a multiplier
                desired_zoom = current_zoom * zoom_delta
            else:
                # For digital zoom, we calculate from the base 1x frame
                desired_zoom = zoom_delta
                
            # Maintain zoom bounds 
            target_zoom = max(1.0, min(desired_zoom, MAX_ZOOM))
            
            # We will draw the UI later so it doesn't get distorted by digital zoom
            
            # Apply EMA smoothing to the raw YOLO position before driving the PID.
            # This prevents the turret from chasing single-frame bounding box noise.
            if ema_bird_x is None:
                ema_bird_x, ema_bird_y = bird_x, bird_y   # initialise on first detect
            else:
                ema_bird_x = EMA_ALPHA * bird_x + (1.0 - EMA_ALPHA) * ema_bird_x
                ema_bird_y = EMA_ALPHA * bird_y + (1.0 - EMA_ALPHA) * ema_bird_y

            # Update PID setpoints with the smoothed position
            pid_pan.setpoint = ema_bird_x
            pid_tilt.setpoint = ema_bird_y
            
            # Calculate motor steps (velocity)
            dx = pid_pan.calculate(turret.x)
            dy = pid_tilt.calculate(turret.y)
            
            # Move the mock turret
            turret.move(dx, dy)
        else:
            # Reset PID integral windup if no target
            pid_pan.integral = 0
            pid_tilt.integral = 0
            pid_pan.last_time = time.time()
            pid_tilt.last_time = time.time()

        # Smooth the zoom transition (slower transition to prevent snapping)
        current_zoom += (target_zoom - current_zoom) * 0.05

        # --- 3. Hardware Zoom or Digital Fallback ---
        display_frame = frame
        disp_turret_x = turret.x
        disp_turret_y = turret.y
        start_x, start_y = 0, 0
        crop_w, crop_h = width, height

        if hardware_zoom_supported:
            hw_zoom_val = default_hw_zoom * current_zoom
            # Try setting the physical camera zoom
            cap.set(cv2.CAP_PROP_ZOOM, hw_zoom_val)
        else:
            # Digital zoom fallback (Option 3)
            if current_zoom > 1.01:
                # Center the digital zoom on the current turret position
                crop_w = int(width / current_zoom)
                crop_h = int(height / current_zoom)
                
                # Keep the crop window strictly inside the screen bounds
                start_x = int(np.clip(turret.x - crop_w / 2, 0, width - crop_w))
                start_y = int(np.clip(turret.y - crop_h / 2, 0, height - crop_h))
                
                # Crop and resize
                cropped_frame = frame[start_y:start_y+crop_h, start_x:start_x+crop_w]
                display_frame = cv2.resize(cropped_frame, (width, height))
                
                # Map turret physical coordinates to the newly zoomed-in display coordinates
                disp_turret_x = (turret.x - start_x) * current_zoom
                disp_turret_y = (turret.y - start_y) * current_zoom

        # --- 4. Visualization HUD ---
        # Draw all secondary targets in the flock
        for t_cx, t_hy, t_x1, t_y1, t_x2, t_y2, t_conf in all_targets:
            # Skip the primary target to avoid drawing over it
            if best_target is not None and t_x1 == best_target[2] and t_y1 == best_target[3]:
                continue
                
            if not hardware_zoom_supported and current_zoom > 1.01:
                zoom_x = width / crop_w
                zoom_y = height / crop_h
                disp_t_x1 = (t_x1 - start_x) * zoom_x
                disp_t_y1 = (t_y1 - start_y) * zoom_y
                disp_t_x2 = (t_x2 - start_x) * zoom_x
                disp_t_y2 = (t_y2 - start_y) * zoom_y
            else:
                disp_t_x1, disp_t_y1, disp_t_x2, disp_t_y2 = t_x1, t_y1, t_x2, t_y2
                
            # Draw a faint blue box for secondary targets (flock members)
            cv2.rectangle(display_frame, (int(disp_t_x1), int(disp_t_y1)), (int(disp_t_x2), int(disp_t_y2)), (100, 50, 0), 1, cv2.LINE_AA)

        if best_target is not None:
            if not hardware_zoom_supported and current_zoom > 1.01:
                zoom_x = width / crop_w
                zoom_y = height / crop_h
                disp_b_x1 = (b_x1 - start_x) * zoom_x
                disp_b_y1 = (b_y1 - start_y) * zoom_y
                disp_b_x2 = (b_x2 - start_x) * zoom_x
                disp_b_y2 = (b_y2 - start_y) * zoom_y
                disp_bird_x = (bird_x - start_x) * zoom_x
                disp_bird_y = (bird_y - start_y) * zoom_y
            else:
                disp_b_x1, disp_b_y1, disp_b_x2, disp_b_y2 = b_x1, b_y1, b_x2, b_y2
                disp_bird_x, disp_bird_y = bird_x, bird_y

            # Draw sleek UI target brackets around the detected bird 
            target_color = (0, 165, 255) # Orange in BGR
            draw_target_bracket(display_frame, disp_b_x1, disp_b_y1, disp_b_x2, disp_b_y2, target_color, thickness=2, length=25)
            draw_hud_text(display_frame, f"LOCKED [{max_conf:.2f}] NEXT: {lock_remaining:.1f}s", (int(disp_b_x1), int(disp_b_y1) - 15), color=target_color, font_scale=0.5)
            cv2.circle(display_frame, (int(disp_bird_x), int(disp_bird_y)), 3, target_color, -1, cv2.LINE_AA)

            draw_hud_text(display_frame, "SYS: TRACKING", (20, 35), color=(0, 0, 255), font_scale=0.6, thickness=2)
            draw_hud_text(display_frame, f"NEXT TARGET: {lock_remaining:.1f}s", (20, 170), color=(0, 165, 255), font_scale=0.6, thickness=2)
        else:
            draw_hud_text(display_frame, "SYS: IDLE [SCANNING]", (20, 35), color=(0, 255, 0), font_scale=0.6, thickness=2)

        # Draw modern "laser crosshair"
        turret_pos = (int(disp_turret_x), int(disp_turret_y))
        draw_modern_crosshair(display_frame, turret_pos, color=(255, 255, 0), radius=35)
        
        # HUD Text
        draw_hud_text(display_frame, f"OPTICS: {current_zoom:.2f}x", (20, 80), color=(255, 255, 0), font_scale=0.6, thickness=2)
        draw_hud_text(display_frame, f"PROC: {gpu_name}", (20, 125), color=(0, 200, 255), font_scale=0.5, thickness=1)

        # Show the frame
        cv2.imshow("Sentinel Reflex - Tracking Simulation", display_frame)

        # --- FPS Throttle ---
        # Sleep for whatever time remains in the target frame budget so the video
        # plays at its native speed rather than as fast as the GPU can process it.
        elapsed = time.time() - now
        sleep_for = target_frame_time - elapsed
        if sleep_for > 0:
            time.sleep(sleep_for)

        # Handle 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
