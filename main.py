# # main.py
# import cv2
# import json
# import numpy as np
# from object_detection import ObjectDetector
# from player_tracking import PlayerTracker
# from team_assignment import assign_entities
# from pressing_intensity import PressingIntensityCalculator, PressureVisualizer

# # Configuration
# PITCH_LENGTH_M = 105.0
# PITCH_WIDTH_M = 68.0
# VIDEO_PATH = 'input_video.mp4'
# ANNOTATED_OUTPUT_PATH = 'annotated_output.avi'
# RESEARCH_VIZ_PATH = 'research_visualization.avi'

# def main(video_path):
#     # Initialize core components
#     detector = ObjectDetector(conf=0.4)
#     tracker = PlayerTracker(dist_threshold=40, detection_threshold=0.3)
#     press_calc = PressingIntensityCalculator(speed_thresh=2.0)
    
#     # Video properties
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         print(f"Error: Could not open video {video_path}")
#         return
        
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
#     # Initialize output videos
#     fourcc = cv2.VideoWriter_fourcc(*'XVID')
#     annotated_out = cv2.VideoWriter(ANNOTATED_OUTPUT_PATH, fourcc, fps, (frame_w, frame_h))
#     research_out = cv2.VideoWriter(RESEARCH_VIZ_PATH, fourcc, fps, (frame_w + frame_w//2, frame_h))
    
#     visualizer = PressureVisualizer((frame_h, frame_w))
    
#     # Pixel to meter conversion
#     ppm_x = frame_w / PITCH_LENGTH_M
#     ppm_y = frame_h / PITCH_WIDTH_M
#     ppm = (ppm_x + ppm_y) / 2.0
    
#     # Data stores
#     prev_cent_px = {}
#     player_vels = {}
#     all_pressures = {}
#     all_positions = {}
#     all_ball_pos = {}
#     track_id_to_team = {}
#     ball_positions_px = {}
#     teams_dict = {}

#     def _bbox_overlap(bbox1, bbox2):
#         """Calculate Intersection-over-Union (IoU) of two bounding boxes."""
#         x1, y1, x2, y2 = bbox1
#         a1, b1, a2, b2 = bbox2

#         # Calculate intersection area
#         x_left = max(x1, a1)
#         y_top = max(y1, b1)
#         x_right = min(x2, a2)
#         y_bottom = min(y2, b2)

#         if x_right < x_left or y_bottom < y_top:
#             return 0.0

#         intersection = (x_right - x_left) * (y_bottom - y_top)
#         area1 = (x2 - x1) * (y2 - y1)
#         area2 = (a2 - a1) * (b2 - b1)
#         return intersection / (area1 + area2 - intersection)


#     frame_idx = 0
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         # 1) Detect and assign entities
#         objs = detector.detect(frame)
#         players, ball_objs = assign_entities(objs, frame)

#         # 2) Track players
#         tracked = tracker.update(players)


#         # 3) Maintain team associations
#         for p in tracked:
#             tid = p['track_id']
#             # p.setdefault('team', 'home')
#             if tid not in track_id_to_team:
#                 # Try to match with current frame's detections
#                 matched = False
#                 for det in players:
#                     # Use IoU or centroid distance instead of exact bbox match
#                     if _bbox_overlap(p['bbox'], det['bbox']) > 0.5:  # Implement this function
#                         track_id_to_team[tid] = det['team']
#                         p['team'] = det['team']
#                         matched = True
#                         break
#                 if not matched:
#                     # Fallback: use previous team if exists, else default
#                     p['team'] = track_id_to_team.get(tid, 'home')
#             else:
#                 p['team'] = track_id_to_team[tid]

#         for p in tracked:
#             try:
#                 teams_dict[str(p['track_id'])] = p['team']
#             except KeyError:
#                 print(f"Warning: Player {p['track_id']} missing 'team' key. Defaulting to 'home'.")
#                 teams_dict[str(p['track_id'])] = 'home'  # Force default
#                 p['team'] = 'home'  # Update the player dict

#         # 4) Calculate metrics
#         for p in tracked:
#             tid = p['track_id']
#             cen_px = np.array(p['centroid'], dtype=float)
#             cen_m = cen_px / ppm
#             if tid in prev_cent_px:
#                 prev_m = prev_cent_px[tid] / ppm
#                 v_m_s = (cen_m - prev_m) * fps
#                 p['vel'] = v_m_s
#                 player_vels[str(tid)] = v_m_s.tolist()
#             else:
#                 p['vel'] = np.zeros(2)
#             p['centroid'] = cen_m
#             prev_cent_px[tid] = cen_px

#         # 5) Pressing calculations
#         pressures = press_calc.frame_pressure(tracked)
#         all_pressures[frame_idx] = pressures
#         all_positions[frame_idx] = {str(p['track_id']): p['centroid'].tolist() for p in tracked}

#         # 6) Ball tracking
#         if ball_objs:
#             x1, y1, x2, y2 = ball_objs[0]['bbox']
#             bx, by = (x1+x2)/2, (y1+y2)/2
#             ball_positions_px[frame_idx] = (bx, by)
#             all_ball_pos[frame_idx] = [bx/ppm, by/ppm]

#         # Generate all visualizations
#         annotated_frame = frame.copy()
#         pressing_frame = frame.copy()
        
#         # Player annotations
#         for p in tracked:
#             x, y = int(p['centroid'][0] * ppm), int(p['centroid'][1] * ppm)
#             color = (0, 0, 255) if p['team'] == 'home' else (255, 0, 0)
            
#             # Draw player markers
#             cv2.ellipse(annotated_frame, (x, y), (20,10), 0, 45, 315, color, 2)
#             cv2.putText(annotated_frame, str(p['track_id']), (x-10,y-20), 
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
#             # Draw pressure percentages
#             if str(p['track_id']) in pressures:
#                 pressure = pressures[str(p['track_id'])]
#                 if pressure > 0.2:
#                     cv2.putText(annotated_frame, f"{int(pressure*100)}%",
#                                (x-15,y+25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)

#         # Pressing intensity heatmap
#         pixel_positions = {str(p['track_id']): (int(p['centroid'][0]*ppm), int(p['centroid'][1]*ppm)) 
#                           for p in tracked}
#         visualizer.update_heatmap(pressures, pixel_positions)
#         pressing_frame = visualizer.get_heatmap_overlay(pressing_frame)

#         if research_out is not None:
#     # Convert positions to pixels
#             pixel_positions = {
#                 str(pid): (int(float(pos[0]) * ppm), int(float(pos[1]) * ppm)) 
#                 for pid, pos in all_positions[frame_idx].items()
#             }
            
#             # Get ball position and velocity for visualization (in PIXELS)
#             ball_pos_px = None
#             ball_vel_px = None
            
#             if frame_idx in ball_positions_px:
#                 # Get current ball position in pixels
#                 bx_px, by_px = ball_positions_px[frame_idx]
#                 ball_pos_px = (bx_px, by_px)
                
#                 # Calculate ball velocity in pixels/frame
#                 if frame_idx > 0 and (frame_idx-1) in ball_positions_px:
#                     prev_bx, prev_by = ball_positions_px[frame_idx-1]
#                     ball_vel_px = [
#                         (bx_px - prev_bx) * fps,  # Convert to pixels/second
#                         (by_px - prev_by) * fps
#                     ]
#                 else:
#                     ball_vel_px = [0, 0]
            
#             # Create research visualization with ball tracking
#             # Change this:
#             research_viz = visualizer.create_research_visualization(
#                 frame.copy(), pressures, pixel_positions, 
#                 player_vels, ball_pos_px, ball_vel_px)
            


            
#             if research_viz is not None:
#                 research_out.write(research_viz)

#         # Progress tracking
#         if frame_idx % 30 == 0:
#             print(f"Processed {frame_idx}/{total_frames} frames ({frame_idx/total_frames*100:.1f}%)")
            
#         frame_idx += 1

#     # Cleanup
#     cap.release()
#     annotated_out.release()
#     research_out.release()
#     cv2.destroyAllWindows()

#     # Save data
#     with open('pressures.json', 'w') as f:
#         json.dump(all_pressures, f)
#     with open('positions.json', 'w') as f:
#         json.dump(all_positions, f)
#     with open('ball_positions.json', 'w') as f:
#         json.dump(all_ball_pos, f)

#     print("✅ Processing complete")
#     print(f"Annotated video: {ANNOTATED_OUTPUT_PATH}")
#     print(f"Research visualization: {RESEARCH_VIZ_PATH}")

# if __name__ == '__main__':
#     main(VIDEO_PATH)



import cv2
import json
import numpy as np
from object_detection import ObjectDetector
from player_tracking import PlayerTracker
from team_assignment import assign_entities
from pressing_intensity import PressingIntensityCalculator, PressureVisualizer

# Configuration
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
VIDEO_PATH = 'input_video.mp4'
ANNOTATED_OUTPUT_PATH = 'annotated_output.mp4'
RESEARCH_VIZ_PATH = 'research_visualization.mp4'

def _bbox_overlap(bbox1, bbox2):
    """Calculate Intersection-over-Union (IoU) of two bounding boxes."""
    x1, y1, x2, y2 = bbox1
    a1, b1, a2, b2 = bbox2
    x_left = max(x1, a1)
    y_top = max(y1, b1)
    x_right = min(x2, a2)
    y_bottom = min(y2, b2)
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    intersection = (x_right - x_left) * (y_bottom - y_top)
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (a2 - a1) * (b2 - b1)
    return intersection / (area1 + area2 - intersection)

def main(video_path):
    detector = ObjectDetector(conf=0.4)
    tracker = PlayerTracker(dist_threshold=40, detection_threshold=0.3)
    press_calc = PressingIntensityCalculator(speed_thresh=2.0)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    annotated_out = cv2.VideoWriter(ANNOTATED_OUTPUT_PATH, fourcc, fps, (frame_w, frame_h))
    research_out = cv2.VideoWriter(RESEARCH_VIZ_PATH, fourcc, fps, (frame_w + frame_w//2, frame_h))
    visualizer = PressureVisualizer((frame_h, frame_w))
    
    ppm_x = frame_w / PITCH_LENGTH_M
    ppm_y = frame_h / PITCH_WIDTH_M
    ppm = (ppm_x + ppm_y) / 2.0
    
    prev_cent_px = {}
    player_vels = {}
    all_pressures = {}
    all_positions = {}
    all_ball_pos = {}
    all_speeds = {}
    track_id_to_team = {}
    ball_positions_px = {}

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1) Detect and assign entities
        objs = detector.detect(frame)
        players, ball_objs = assign_entities(objs, frame)

        # 2) Track players
        tracked = tracker.update(players)

        # 3) Maintain team associations with IoU matching
        for p in tracked:
            tid = p['track_id']
            p.setdefault('team', 'home')
            if tid not in track_id_to_team:
                best_iou = 0.4
                best_team = 'home'
                for det in players:
                    iou = _bbox_overlap(p['bbox'], det['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_team = det['team']
                track_id_to_team[tid] = best_team
            p['team'] = track_id_to_team[tid]

        teams_dict = {str(p['track_id']): p['team'] for p in tracked}

        # 4) Calculate metrics
        for p in tracked:
            tid = p['track_id']
            cen_px = np.array(p['centroid'], dtype=float)
            cen_m = cen_px / ppm
            if tid in prev_cent_px:
                prev_m = prev_cent_px[tid] / ppm
                v_m_s = (cen_m - prev_m) * fps
                p['vel'] = v_m_s
                player_vels[str(tid)] = v_m_s.tolist()
            else:
                p['vel'] = np.zeros(2)
                player_vels[str(tid)] = [0.0, 0.0]
            p['speed'] = float(np.linalg.norm(p['vel']))
            p['centroid'] = cen_m
            prev_cent_px[tid] = cen_px

        # 5) Pressing calculations
        pressures = press_calc.frame_pressure(tracked)
        all_pressures[frame_idx] = pressures
        all_positions[frame_idx] = {str(p['track_id']): p['centroid'].tolist() for p in tracked}
        all_speeds[frame_idx] = {str(p['track_id']): p['speed'] for p in tracked}

        # 6) Ball tracking
        if ball_objs:
            x1, y1, x2, y2 = ball_objs[0]['bbox']
            bx, by = (x1+x2)/2, (y1+y2)/2
            ball_positions_px[frame_idx] = (bx, by)
            all_ball_pos[frame_idx] = [bx/ppm, by/ppm]

        # 7) Generate visualizations
        annotated_frame = frame.copy()
        pixel_positions = {str(p['track_id']): (int(p['centroid'][0]*ppm), int(p['centroid'][1]*ppm)) for p in tracked}

        # Player annotations
        for p in tracked:
            x, y = pixel_positions[str(p['track_id'])]
            color = (0, 0, 255) if p['team'] == 'home' else (255, 0, 0)
            cv2.ellipse(annotated_frame, (x, y+15), (20,10), 0, 0, 360, color, 2)
            cv2.putText(annotated_frame, f"{p['track_id']}", (x-10, y-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(annotated_frame, f"{p['speed']:.1f} m/s", (x-15, y-35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
            if str(p['track_id']) in pressures:
                pressure = pressures[str(p['track_id'])]
                if pressure > 0.2:
                    cv2.putText(annotated_frame, f"{int(pressure*100)}%", (x-15, y+25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)

        # Ball annotation
        if ball_objs:
            bx, by = int(ball_positions_px[frame_idx][0]), int(ball_positions_px[frame_idx][1])
            cv2.circle(annotated_frame, (bx, by), 10, (0, 0, 255), -1)
            arrow_length = 20
            cv2.arrowedLine(annotated_frame, (bx, by), (bx, by - arrow_length), (0, 0, 255), 2, tipLength=0.5)

        # Pressing heatmap
        visualizer.update_heatmap(pressures, pixel_positions)
        pressing_frame = visualizer.get_heatmap_overlay(frame.copy())

        # Research visualization
        ball_vel = [0, 0]
        if frame_idx > 0 and frame_idx in ball_positions_px and (frame_idx-1) in ball_positions_px:
            prev_bx, prev_by = ball_positions_px[frame_idx-1]
            bx, by = ball_positions_px[frame_idx]
            ball_vel = [(bx - prev_bx)*fps, (by - prev_by)*fps]
        research_viz = visualizer.create_research_visualization(
            frame.copy(),
            pressures,
            pixel_positions,
            teams_dict,
            player_vels,
            ball_positions_px.get(frame_idx, None),
            ball_vel
        )

        # Write frames
        annotated_out.write(annotated_frame)
        research_out.write(research_viz if research_viz is not None else frame)

        if frame_idx % 30 == 0:
            print(f"Processed {frame_idx}/{total_frames} frames ({frame_idx/total_frames*100:.1f}%)")
        frame_idx += 1

    # Cleanup and saving
    cap.release()
    annotated_out.release()
    research_out.release()
    cv2.destroyAllWindows()

    with open('pressures.json', 'w') as f:
        json.dump(all_pressures, f)
    with open('positions.json', 'w') as f:
        json.dump(all_positions, f)
    with open('ball_positions.json', 'w') as f:
        json.dump(all_ball_pos, f)
    with open('speeds.json', 'w') as f:
        json.dump(all_speeds, f)

    print("✅ Processing complete")
    print(f"Annotated video: {ANNOTATED_OUTPUT_PATH}")
    print(f"Research visualization: {RESEARCH_VIZ_PATH}")

if __name__ == '__main__':
    main(VIDEO_PATH)
