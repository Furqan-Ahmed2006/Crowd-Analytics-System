import cv2
import numpy as np
import time
from collections import defaultdict, deque
from ultralytics import YOLO

model = YOLO('yolov8s.pt') 

video_path = "mall_surveillance.mp4"
cap = cv2.VideoCapture(video_path)

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('crowd_analytics_centered_log.mp4', fourcc, 30.0, (FRAME_WIDTH, FRAME_HEIGHT))

ZONE_A_BOUNDS = (0, 426)
ZONE_B_BOUNDS = (426, 853)
ZONE_C_BOUNDS = (853, 1280)
ZONE_OVERCROWD_LIMIT = 20

track_history = defaultdict(lambda: deque(maxlen=20))

global_unique_ids = set()
zone_unique_ids = {'Zone A': set(), 'Zone B': set(), 'Zone C': set()}

accumulation_matrix = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.float32)
DECAY_FACTOR = 0.990

total_frames = 0

GROWTH_BUFFER_LEN = 300
zone_a_history = deque(maxlen=GROWTH_BUFFER_LEN)
zone_b_history = deque(maxlen=GROWTH_BUFFER_LEN)
zone_c_history = deque(maxlen=GROWTH_BUFFER_LEN)

event_logs = deque(maxlen=4)
last_logged_states = {"Zone A": False, "Zone B": False, "Zone C": False, "Density": "LOW"}

def draw_transparent_rect(img, pt1, pt2, color, alpha=0.65):
    sub_img = img[pt1[1]:pt2[1], pt1[0]:pt2[0]]
    rect = np.full(sub_img.shape, color, dtype=np.uint8)
    res = cv2.addWeighted(sub_img, 1 - alpha, rect, alpha, 0)
    img[pt1[1]:pt2[1], pt1[0]:pt2[0]] = res

def get_formatted_time(frame_num, fps=30.0):
    total_seconds = int(frame_num / fps)
    mins = total_seconds // 60
    secs = total_seconds % 60
    return f"[{mins:02d}:{secs:02d}]"

while cap.isOpened():
    start_time = time.time()
    ret, frame = cap.read()
    if not ret:
        break

    total_frames += 1
    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

    results = model.track(frame, persist=True, tracker="bytetrack.yaml", 
                          conf=0.05, imgsz=1280, classes=[0], verbose=False)

    accumulation_matrix *= DECAY_FACTOR
    current_frame_occupancy = 0
    overcrowded_zones = []

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().tolist()
        current_frame_occupancy = len(boxes)

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            foot_x = int((x1 + x2) / 2)
            foot_y = int(y2)

            global_unique_ids.add(track_id)

            if foot_x < ZONE_A_BOUNDS[1]:
                person_zone = "Zone A"
            elif foot_x < ZONE_B_BOUNDS[1]:
                person_zone = "Zone B"
            else:
                person_zone = "Zone C"

            zone_unique_ids[person_zone].add(track_id)

            is_zone_crowded = len(zone_unique_ids[person_zone]) >= ZONE_OVERCROWD_LIMIT
            box_color = (0, 0, 255) if is_zone_crowded else (0, 255, 0)

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 1)
            cv2.putText(frame, f"ID #{track_id}", (int(x1), max(12, int(y1) - 4)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

            if 0 <= foot_x < FRAME_WIDTH and 0 <= foot_y < FRAME_HEIGHT:
                accumulation_matrix[max(0, foot_y-8):min(FRAME_HEIGHT, foot_y+8),
                                    max(0, foot_x-8):min(FRAME_WIDTH, foot_x+8)] += 30.0

            track_history[track_id].append((foot_x, foot_y))
            if len(track_history[track_id]) > 1:
                pts = np.array(track_history[track_id], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], isClosed=False, color=(255, 255, 0), thickness=1)

    total_unique_footfall = len(global_unique_ids)
    zone_a_total = len(zone_unique_ids['Zone A'])
    zone_b_total = len(zone_unique_ids['Zone B'])
    zone_c_total = len(zone_unique_ids['Zone C'])

    zone_totals = {'Zone A': zone_a_total, 'Zone B': zone_b_total, 'Zone C': zone_c_total}

    for z_name, z_tot in zone_totals.items():
        if z_tot >= ZONE_OVERCROWD_LIMIT:
            overcrowded_zones.append(z_name)

    zone_a_history.append(zone_a_total)
    zone_b_history.append(zone_b_total)
    zone_c_history.append(zone_c_total)

    growth_rates = {
        'Zone A': zone_a_total - zone_a_history[0],
        'Zone B': zone_b_total - zone_b_history[0],
        'Zone C': zone_c_total - zone_c_history[0]
    }

    most_crowded_zone = max(zone_totals, key=zone_totals.get)
    fastest_growing_zone = max(growth_rates, key=growth_rates.get)
    safest_zone = min(zone_totals, key=zone_totals.get)

    if total_unique_footfall < 30:
        density_label, density_color = "LOW", (0, 255, 0)
    elif total_unique_footfall < 70:
        density_label, density_color = "MEDIUM", (0, 255, 255)
    elif total_unique_footfall < 120:
        density_label, density_color = "HIGH", (0, 165, 255)
    else:
        density_label, density_color = "CRITICAL", (0, 0, 255)

    timestamp = get_formatted_time(total_frames)
    for z_name in ['Zone A', 'Zone B', 'Zone C']:
        is_over = zone_totals[z_name] >= ZONE_OVERCROWD_LIMIT
        if is_over and not last_logged_states[z_name]:
            event_logs.append(f"{timestamp} [ALERT] {z_name} Threshold Reached ({zone_totals[z_name]} P)")
            last_logged_states[z_name] = True
        elif not is_over and last_logged_states[z_name]:
            event_logs.append(f"{timestamp} [INFO] {z_name} Occupancy Normalized")
            last_logged_states[z_name] = False

    heatmap_norm = np.clip(accumulation_matrix, 0, 255).astype(np.uint8)
    heatmap_blur = cv2.GaussianBlur(heatmap_norm, (35, 35), 0)
    heatmap_color = cv2.applyColorMap(heatmap_blur, cv2.COLORMAP_JET)

    overlay_frame = cv2.addWeighted(heatmap_color, 0.40, frame, 0.60, 0)

    cv2.line(overlay_frame, (ZONE_A_BOUNDS[1], 0), (ZONE_A_BOUNDS[1], FRAME_HEIGHT), (255, 255, 255), 1)
    cv2.line(overlay_frame, (ZONE_B_BOUNDS[1], 0), (ZONE_B_BOUNDS[1], FRAME_HEIGHT), (255, 255, 255), 1)

    for z_title, x_pos, z_cnt in [("ZONE A", 40, zone_a_total), 
                                  ("ZONE B", 480, zone_b_total), 
                                  ("ZONE C", 920, zone_c_total)]:
        draw_transparent_rect(overlay_frame, (x_pos, 660), (x_pos + 310, 710), (0, 0, 0), alpha=0.75)
        cv2.putText(overlay_frame, f"{z_title}  |  Unique Footfall: {z_cnt}", (x_pos + 10, 692), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

    end_time = time.time()
    inference_time = (end_time - start_time) * 1000
    fps = 1.0 / (end_time - start_time)

    draw_transparent_rect(overlay_frame, (10, 10), (370, 160), (15, 15, 15), alpha=0.75)
    cv2.rectangle(overlay_frame, (10, 10), (370, 160), (0, 255, 255), 1)

    cv2.putText(overlay_frame, f"FPS: {fps:.1f}  |  Latency: {inference_time:.0f}ms", (20, 32), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(overlay_frame, f"Total Unique Visitors: {total_unique_footfall}", (20, 68), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv2.putText(overlay_frame, f"Live In-Frame Occupancy: {current_frame_occupancy}", (20, 100), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1)
    cv2.putText(overlay_frame, f"Density Status: {density_label}", (20, 138), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, density_color, 2)

    draw_transparent_rect(overlay_frame, (830, 10), (1270, 160), (15, 15, 15), alpha=0.75)
    cv2.rectangle(overlay_frame, (830, 10), (1270, 160), (0, 255, 0), 1)

    cv2.putText(overlay_frame, "ZONE FOOTFALL INTELLIGENCE", (845, 32), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)
    cv2.putText(overlay_frame, f"Most Crowded   : {most_crowded_zone} ({zone_totals[most_crowded_zone]} Total)", 
                (845, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 255), 2)
    
    g_val = growth_rates[fastest_growing_zone]
    g_str = f"+{g_val} Persons" if g_val >= 0 else f"{g_val} Persons"
    cv2.putText(overlay_frame, f"Fastest Growing : {fastest_growing_zone} ({g_str} / 10s)", 
                (845, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 165, 255), 2)
    cv2.putText(overlay_frame, f"Safest Zone     : {safest_zone} ({zone_totals[safest_zone]} Total)", 
                (845, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 2)
    if overcrowded_zones:
        alert_str = f"ALERT: OVERCROWDED {', '.join(overcrowded_zones)}"
        draw_transparent_rect(overlay_frame, (380, 15), (820, 60), (0, 0, 180), alpha=0.85)
        cv2.rectangle(overlay_frame, (380, 15), (820, 60), (0, 0, 255), 2)
        cv2.putText(overlay_frame, alert_str, (395, 43), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

    if event_logs:
        num_logs = min(len(event_logs), 4)
        box_y1 = 70
        box_y2 = 70 + 26 + (num_logs * 22)
        
        draw_transparent_rect(overlay_frame, (380, box_y1), (820, box_y2), (10, 10, 10), alpha=0.75)
        cv2.rectangle(overlay_frame, (380, box_y1), (820, box_y2), (0, 255, 255), 1)
        
        cv2.putText(overlay_frame, "SYSTEM EVENT LOG", (400, box_y1 + 18), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
        
        y_offset = box_y1 + 38
        for log_entry in list(event_logs)[-4:]:
            cv2.putText(overlay_frame, log_entry, (400, y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)
            y_offset += 22

    out.write(overlay_frame)
    cv2.imshow("Enterprise Unique Person Tracking Engine", overlay_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()