import cv2
import os
import numpy as np

def play_side_by_side(cpu_folder, gpu_folder, fps=15, scale=1.0):
    # --- 1. SETUP & LOADING ---
    cpu_files = sorted([f for f in os.listdir(cpu_folder) if f.endswith('.ppm')],
                       key=lambda x: int(x.replace("frame_", "").replace(".ppm", "")))
    gpu_files = sorted([f for f in os.listdir(gpu_folder) if f.endswith('.ppm')],
                       key=lambda x: int(x.replace("frame_", "").replace(".ppm", "")))

    if not cpu_files or not gpu_files:
        print("Error: Frames missing. Ensure you ran the C++ code for both devices.")
        return

    total_frames = min(len(cpu_files), len(gpu_files))
    delay = int(1000 / fps)
    
    # Check first image to determine canvas size
    sample = cv2.imread(os.path.join(cpu_folder, cpu_files[0]))
    if sample is None:
        print("Error reading first frame.")
        return

    # Apply scale
    img_h, img_w = sample.shape[:2]
    img_h = int(img_h * scale)
    img_w = int(img_w * scale)

    # --- LAYOUT CONFIGURATION ---
    padding = 60
    header_height = 200
    footer_height = 80
    border_thickness = 2
    
    # Total Canvas Size
    canvas_w = (img_w * 2) + (padding * 3)
    canvas_h = header_height + img_h + footer_height
    
    # Grid size for footer (matches visualisation run in C++)
    grid_size = 400 
    
    print(f"🎬 Playing {total_frames} frames...")

    # --- 2. PLAYBACK LOOP ---
    for i in range(total_frames):
        img_cpu = cv2.imread(os.path.join(cpu_folder, cpu_files[i]))
        img_gpu = cv2.imread(os.path.join(gpu_folder, gpu_files[i]))

        if img_cpu is None or img_gpu is None:
            break

        if scale != 1.0:
            img_cpu = cv2.resize(img_cpu, (img_w, img_h), interpolation=cv2.INTER_AREA)
            img_gpu = cv2.resize(img_gpu, (img_w, img_h), interpolation=cv2.INTER_AREA)

        # Create Canvas (Dark Grey)
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        canvas[:] = (30, 30, 30)

        # --- COORDINATE CALCULATIONS ---
        y_title_main = 50
        y_legend_start = 90
        y_subtitle_baseline = header_height - 20
        y_box_start = header_height
        
        x_cpu = padding
        x_gpu = padding + img_w + padding

        # --- DRAW BOXES ---
        cv2.rectangle(canvas, 
                     (x_cpu - border_thickness, y_box_start - border_thickness), 
                     (x_cpu + img_w + border_thickness, y_box_start + img_h + border_thickness), 
                     (255, 255, 255), border_thickness)
        
        cv2.rectangle(canvas, 
                     (x_gpu - border_thickness, y_box_start - border_thickness), 
                     (x_gpu + img_w + border_thickness, y_box_start + img_h + border_thickness), 
                     (255, 255, 255), border_thickness)

        # --- PASTE IMAGES ---
        canvas[y_box_start:y_box_start+img_h, x_cpu:x_cpu+img_w] = img_cpu
        canvas[y_box_start:y_box_start+img_h, x_gpu:x_gpu+img_w] = img_gpu

        # --- ADD TEXT LABELS ---
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # 1. Main Header
        main_title = "Forest Fire Simulation - OpenCL Comparison"
        title_size = cv2.getTextSize(main_title, font, 1.2, 2)[0]
        title_x = (canvas_w - title_size[0]) // 2
        cv2.putText(canvas, main_title, (title_x, y_title_main), font, 1.2, (255, 255, 255), 2)

        # 2. LEGEND (Centered below title)
        legend_y = y_legend_start
        legend_x_start = (canvas_w // 2) - 150
        
        # Empty (Black box)
        cv2.rectangle(canvas, (legend_x_start, legend_y), (legend_x_start + 20, legend_y + 20), (0, 0, 0), -1)
        cv2.rectangle(canvas, (legend_x_start, legend_y), (legend_x_start + 20, legend_y + 20), (100, 100, 100), 1)
        cv2.putText(canvas, "Empty", (legend_x_start + 30, legend_y + 15), font, 0.6, (200, 200, 200), 1)

        # Tree (Green box)
        cv2.rectangle(canvas, (legend_x_start + 110, legend_y), (legend_x_start + 130, legend_y + 20), (0, 255, 0), -1)
        cv2.putText(canvas, "Tree", (legend_x_start + 140, legend_y + 15), font, 0.6, (200, 200, 200), 1)

        # Burning (Red box)
        cv2.rectangle(canvas, (legend_x_start + 210, legend_y), (legend_x_start + 230, legend_y + 20), (0, 0, 255), -1)
        cv2.putText(canvas, "Burning", (legend_x_start + 240, legend_y + 15), font, 0.6, (200, 200, 200), 1)

        # 3. DEVICE TITLES (Above each box)
        # CPU
        cpu_title = "CPU Execution"
        cpu_title_size = cv2.getTextSize(cpu_title, font, 0.9, 2)[0]
        cpu_title_x = x_cpu + (img_w - cpu_title_size[0]) // 2
        cv2.putText(canvas, cpu_title, (cpu_title_x, y_subtitle_baseline), font, 0.9, (200, 200, 200), 2)

        # GPU
        gpu_title = "GPU Execution"
        gpu_title_size = cv2.getTextSize(gpu_title, font, 0.9, 2)[0]
        gpu_title_x = x_gpu + (img_w - gpu_title_size[0]) // 2
        cv2.putText(canvas, gpu_title, (gpu_title_x, y_subtitle_baseline), font, 0.9, (200, 200, 200), 2)

        # 4. FOOTER (Frame Counter & Grid Info)
        footer_y = canvas_h - 30
        
        frame_text = f"Frame: {i+1}/{total_frames}"
        frame_size = cv2.getTextSize(frame_text, font, 0.7, 1)[0]
        
        grid_text = f"Grid Size: {grid_size} x {grid_size}"
        grid_size_text = cv2.getTextSize(grid_text, font, 0.7, 1)[0]
        
        total_footer_w = frame_size[0] + 50 + grid_size_text[0]
        start_x = (canvas_w - total_footer_w) // 2
        
        cv2.putText(canvas, frame_text, (start_x, footer_y), font, 0.7, (150, 150, 150), 1)
        cv2.putText(canvas, grid_text, (start_x + frame_size[0] + 50, footer_y), font, 0.7, (150, 150, 150), 1)

        # --- DISPLAY ---
        cv2.imshow("Forest Fire Simulation - CPU vs GPU", canvas)

        key = cv2.waitKey(delay) & 0xFF
        if key == ord('q') or key == 27:
            break
        if cv2.getWindowProperty("Forest Fire Simulation - CPU vs GPU", cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    play_side_by_side("frames_cpu", "frames_gpu", fps=30, scale=1.0)