import cv2
import os
import numpy as np

def split_video(input_path, output_folder, frames_per_clip=150):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(input_path)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    clip_idx = 0
    while True:
        output_filename = f"traffic_clip_{clip_idx+1:02d}.mp4"
        output_path = os.path.join(output_folder, output_filename)
        
        # Check if we have enough frames left for a full clip (or at least 1)
        # Actually easier to just write and check if we wrote anything
        frames_written = 0
        
        # Buffer frames? No, just write to temp and rename? 
        # Simpler: Open writer, try to write N frames.
        
        frames_buffer = []
        for _ in range(frames_per_clip):
            ret, frame = cap.read()
            if not ret:
                break
            frames_buffer.append(frame)
            
        if not frames_buffer:
            break
            
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame in frames_buffer:
            out.write(frame)
        
        out.release()
        print(f"  Saved: {output_path} ({len(frames_buffer)} frames)")
        clip_idx += 1

        
    cap.release()
    print("Done!")

if __name__ == "__main__":
    print(f"Splitting datasets/Aerial_Sample/Aerial.mp4 into clips of 90 frames...")
    split_video("datasets/Aerial_Sample/Aerial.mp4", "datasets/Aerial_Small", frames_per_clip=90) # 3 seconds each
