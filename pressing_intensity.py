# pressing_intensity.py
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter

def tti_pressing_intensity(p1, p2, v1, v2, reaction_time, max_velocity):
    """Calculate Time-to-Intercept for pressing intensity"""
    # Handle empty arrays
    if len(p1) == 0 or len(p2) == 0:
        return np.array([])
        
    u = (p1 + v1) - p1  # Adjusted velocity of Pressing Players
    d2 = (p2 + v2)      # Destination of Players Under Pressure

    # Create vectorized motion vectors
    v = d2[:, None, :] - p1[None, :, :]  # Relative motion vector

    # Calculate magnitudes with protective zeros
    u_mag = np.linalg.norm(u, axis=-1)  # Magnitude of Pressing Players velocity
    v_mag = np.linalg.norm(v, axis=-1)  # Magnitude of relative motion vector

    # Prevent division by zero
    u_mag = np.where(u_mag == 0, 1e-10, u_mag)
    v_mag = np.where(v_mag == 0, 1e-10, v_mag)
    
    # Calculate angle between vectors
    dot_product = np.sum(v * u[None, :, :], axis=-1)
    cosine = dot_product / (v_mag * u_mag[None, :])
    angle = np.arccos(np.clip(cosine, -1.0, 1.0))  

    # Reaction positions and distance
    r_reaction = p1 + v1 * reaction_time  # Adjusted position after reaction time
    d = d2[:, None, :] - r_reaction[None, :, :]  # Distance vector after reaction time

    # Total time calculation
    t = (u_mag[None, :] * angle / np.pi +  # Time from angular adjustment
         reaction_time +                   # Add reaction time
         np.linalg.norm(d, axis=-1) / max_velocity)  # Time from running distance

    return t

class PressingIntensityCalculator:
    """Pressing intensity calculator based on Bekkers (2024)"""
    def __init__(self, speed_thresh=2.0, tau_r=0.5, v_max=8.5, T=1.5, sigma=0.45):
        self.speed_thresh = speed_thresh  # Speed threshold for active pressing (m/s)
        self.tau_r = tau_r                # Reaction time (seconds)
        self.v_max = v_max                # Maximum player velocity (m/s)
        self.T = T                        # Time window for interception (seconds)
        self.sigma = sigma                # Parameter for logistic function
        self.const = np.pi * np.sqrt(3) * sigma
        self.prev_pressures = {}          # For temporal smoothing
        self.smoothing_factor = 0.3       # Smoothing factor for stability
    
    def frame_pressure(self, players, ball_position=None):
        """Calculate pressing intensity for each player in a single frame"""
        # Split by team
        defs = [p for p in players if p['team']=='home']
        atks = [p for p in players if p['team']=='away']
        
        # Return empty dict if no players from either team
        if not defs or not atks:
            return {atk['track_id']: 0.0 for atk in atks}
        
        # Build position and velocity arrays
        D = np.vstack([d['centroid'] for d in defs]) # (nD,2)
        Vd = np.vstack([d['vel'] for d in defs])     # (nD,2)
        A = np.vstack([a['centroid'] for a in atks]) # (nA,2)
        Va = np.vstack([a['vel'] for a in atks])     # (nA,2)
        
        # Calculate time to intercept using the vectorized function
        tau_i = tti_pressing_intensity(D, A, Vd, Va, self.tau_r, self.v_max)
        
        # Apply speed threshold for active pressing
        speeds = np.linalg.norm(Vd, axis=1)
        active = speeds >= self.speed_thresh
        tau_i[:, ~active] = np.inf  # Set inactive players' times to infinity
        
        # Convert to probabilities using logistic function
        Z = (self.T - tau_i) * self.const
        Pij = 1.0 / (1.0 + np.exp(-Z))
        
        # Calculate total pressure: 1 - Π(1 - p_ij)
        Pno = np.prod(1 - Pij, axis=1)
        Pj = 1 - Pno
        
        # Apply temporal smoothing
        pressures = {}
        for i, player in enumerate(atks):
            player_id = player['track_id']
            current = float(Pj[i])
            
            if player_id in self.prev_pressures:
                smoothed = (self.smoothing_factor * self.prev_pressures[player_id] + 
                           (1 - self.smoothing_factor) * current)
            else:
                smoothed = current
                
            pressures[player_id] = smoothed
            self.prev_pressures[player_id] = smoothed
        
        return pressures

class PressureVisualizer:
    """Visualizes pressing intensity as heatmap overlays"""
    def __init__(self, frame_shape, decay_factor=0.85, blur_sigma=9):
        self.frame_h, self.frame_w = frame_shape[:2]
        self.heatmap_canvas = np.zeros((self.frame_h, self.frame_w), dtype=np.float32)
        self.decay_factor = decay_factor
        self.blur_sigma = blur_sigma
        self.max_pressure = 0.01  # Initial value to prevent division by zero
        
    def update_heatmap(self, pressures, player_positions):
        """Update heatmap with current frame's pressure values"""
        # Apply temporal decay
        self.heatmap_canvas *= self.decay_factor
        
        # Add new pressure points
        pressure_added = False
        for pid, pos in player_positions.items():
            if pid in pressures:
                pressure = pressures[pid]
                x, y = int(pos[0]), int(pos[1])
                
                # Skip if out of bounds
                if not (0 <= x < self.frame_w and 0 <= y < self.frame_h):
                    continue
                    
                # Radius based on pressure (higher pressure = larger radius)
                radius = max(int(40 * pressure), 8)  # Increased radius for visibility
                
                # Add pressure circle to heatmap
                cv2.circle(self.heatmap_canvas, (x, y), radius, pressure, thickness=-1)
                pressure_added = True
                
                # Update max observed pressure
                self.max_pressure = max(self.max_pressure, pressure)
        
        # Apply smoothing if any pressure was added
        if pressure_added:
            self.heatmap_canvas = gaussian_filter(self.heatmap_canvas, sigma=self.blur_sigma)
    
    def get_heatmap_overlay(self, frame):
        """Apply pressure heatmap as overlay on video frame"""
        # Make sure frame is the right size
        if frame is None or frame.shape[0] != self.frame_h or frame.shape[1] != self.frame_w:
            return None
            
        # Normalize heatmap for visualization (0-1 range)
        if np.max(self.heatmap_canvas) > 0:
            normalized = self.heatmap_canvas / np.max(self.heatmap_canvas)
        else:
            normalized = self.heatmap_canvas
            
        # Convert to color
        heatmap_u8 = (normalized * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        
        # Create mask for better blending
        mask = normalized > 0.05  # Lower threshold for more visible areas
        mask = mask.astype(np.float32)
        mask = gaussian_filter(mask, sigma=3)
        mask = np.stack([mask] * 3, axis=2)
            
        # Blend the original frame with heatmap
        result = frame.copy()
        # Only apply heatmap where mask is positive
        idx = mask > 0.1
        if np.any(idx):
            result[idx] = (0.6 * frame[idx] + 0.4 * heatmap_color[idx]).astype(np.uint8)
            
        return result
    
    def create_research_visualization(self, frame, pressures, positions, velocities=None, ball_position=None, ball_velocity=None):
        """Create research visualization with 11x11 grid, movement arrows and ball tracking"""
        h, w = frame.shape[:2]
        
        # Create pitch canvas
        pitch = np.ones((h, w, 3), dtype=np.uint8) * 255
        
        # Draw pitch markings
        cv2.rectangle(pitch, (0, 0), (w-1, h-1), (120, 170, 120), 2)
        cv2.circle(pitch, (w//2, h//2), h//10, (120, 170, 120), 1)
        cv2.line(pitch, (w//2, 0), (w//2, h), (120, 170, 120), 1)
        
        # Draw penalty areas
        pen_width = w // 6
        pen_height = h // 3
        cv2.rectangle(pitch, (0, (h-pen_height)//2), (pen_width, (h+pen_height)//2), (120, 170, 120), 1)
        cv2.rectangle(pitch, (w-pen_width, (h-pen_height)//2), (w, (h+pen_height)//2), (120, 170, 120), 1)
        
        # Calculate grid dimensions
        grid_width = w // 2
        grid_height = h
        grid = np.ones((grid_height, grid_width, 3), dtype=np.uint8) * 255
        
        # Draw grid lines
        for i in range(0, grid_width+1, grid_width//11):
            cv2.line(grid, (i, 0), (i, grid_height), (220, 220, 220), 1)
        
        for i in range(0, grid_height+1, grid_height//11):
            cv2.line(grid, (0, i), (grid_width, i), (220, 220, 220), 1)
            
        # Add title
        cv2.putText(grid, f"Active Pressing [v > 2.0m/s]", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(grid, "Under Pressure", (grid_width//2-60, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                   
        # Grid cell dimensions
        cell_w = grid_width // 11
        cell_h = grid_height // 11
        
        # Draw column headers (attacking players)
        for col in range(11):
            x = col * cell_w + cell_w//2
            cv2.putText(grid, f"{col+1}", (x-5, 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 180), 1)
        
        # Draw vertical dashed separators (as in the reference image)
        x_mid = 5 * cell_w
        for y in range(0, grid_height, 10):
            cv2.line(grid, (x_mid, y), (x_mid, min(y+5, grid_height)), (100, 100, 100), 1)
        
        # Draw row headers and fill cells
        for row in range(11):
            y = row * cell_h + cell_h//2
            
            # Row headers (pressing team numbers)
            cv2.putText(grid, f"{row+1}", (5, y+5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 0, 0), 1)
            
            # Fill cells with pressure values
            for col in range(11):
                cell_x1 = col * cell_w
                cell_y1 = row * cell_h
                cell_x2 = (col+1) * cell_w
                cell_y2 = (row+1) * cell_h
                
                # Map player IDs to grid cells
                pressure = 0
                for pid, p in pressures.items():
                    if int(pid) % 11 == col and row == (int(pid) // 11) % 11:
                        pressure = max(pressure, p)
                
                # Display pressure value in cell
                if pressure > 0.05:
                    # Color cell based on pressure
                    intensity = int(255 * pressure)
                    color = (0, 0, intensity)
                    cv2.rectangle(grid, (cell_x1, cell_y1), (cell_x2, cell_y2), color, -1)
                    
                    # Add percentage text
                    percent = f"{int(pressure*100)}%"
                    cv2.putText(grid, percent, (cell_x1+5, cell_y1+cell_h//2), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                else:
                    # Show 0% in cells with no significant pressure
                    cv2.putText(grid, "0%", (cell_x1+5, cell_y1+cell_h//2),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
        
        # Draw players on pitch with movement arrows
        for pid, pos in positions.items():
            x, y = pos
            team = 'away' if str(pid) in pressures else 'home'
            color = (0, 0, 255) if team == 'away' else (255, 0, 0)
            
            # Draw player circle
            cv2.circle(pitch, (int(x), int(y)), 10, color, -1)
            
            # Draw player ID
            cv2.putText(pitch, str(pid), (int(x)-4, int(y)+4), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Draw movement arrows if velocities are provided
            if velocities and str(pid) in velocities:
                vx, vy = velocities[str(pid)]
                # Scale velocity for visibility
                scale = 15  # Increased scale for better visibility
                vlen = np.sqrt(vx**2 + vy**2)
                
                if vlen > 0.5:  # Only draw arrows for significant movement
                    arrow_end_x = int(x + vx * scale)
                    arrow_end_y = int(y + vy * scale)
                    
                    cv2.arrowedLine(pitch, (int(x), int(y)), 
                                   (arrow_end_x, arrow_end_y), 
                                   (0, 0, 0), 2, tipLength=0.3)
        
        # Draw ball on pitch if position is provided
        if ball_position is not None:
            bx, by = ball_position
            # Draw ball as red circle with white outline
            cv2.circle(pitch, (int(bx), int(by)), 6, (0, 0, 255), -1)  # Red fill
            cv2.circle(pitch, (int(bx), int(by)), 7, (255, 255, 255), 1)  # White outline
            
            # Draw ball movement arrow if velocity provided
            if ball_velocity is not None:
                bvx, bvy = ball_velocity
                b_vlen = np.sqrt(bvx**2 + bvy**2)
                
                if b_vlen > 0.5:  # Only draw arrows for significant movement
                    ball_scale = 25  # Increased scale for better visibility
                    ball_arrow_end_x = int(bx + bvx * ball_scale)
                    ball_arrow_end_y = int(by + bvy * ball_scale)
                    
                    # Draw red arrow with thicker line
                    cv2.arrowedLine(pitch, (int(bx), int(by)), 
                                (ball_arrow_end_x, ball_arrow_end_y), 
                                (0, 0, 255), 3, tipLength=0.4)  # Red color, thicker line
        
        # Combine pitch and grid
        result = np.zeros((h, w + grid_width, 3), dtype=np.uint8)
        result[:, :w] = pitch
        result[:, w:] = grid
        
        return result
    

