import cv2
import numpy as np
import os
import urllib.request

# 1. Standard 5-point coordinates for perfectly leveled 112x112 output
# Order: Person's Right Eye, Left Eye, Nose, Right Mouth Corner, Left Mouth Corner
DST_POINTS = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041]
], dtype=np.float32)

def align_face(image, face_data):
    # Extract the 5 landmarks from YuNet outputx
    # YuNet output format: [x, y, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rc, y_rc, x_lc, y_lc, score]
    src_points = np.array([
        [face_data[4], face_data[5]],   # Right Eye
        [face_data[6], face_data[7]],   # Left Eye
        [face_data[8], face_data[9]],   # Nose Tip
        [face_data[10], face_data[11]], # Right Mouth Corner
        [face_data[12], face_data[13]]  # Left Mouth Corner
    ], dtype=np.float32)
    
    # Calculate affine transform matrix
    M, _ = cv2.estimateAffinePartial2D(src_points, DST_POINTS)
    
    # Warp the image to output a 112x112 leveled face
    aligned = cv2.warpAffine(image, M, (112, 112), borderValue=0.0)
    return aligned

def main():
    # 2. Auto-download the lightweight YuNet model if missing
    model_path = "face_detection_yunet_2023mar.onnx"
    if not os.path.exists(model_path):
        print("Downloading OpenCV YuNet face detection model (~340KB)...")
        url = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        urllib.request.urlretrieve(url, model_path)
    
    # 3. Initialize Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Read a test frame to lock in the camera's resolution
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read from webcam.")
        return
    h, w, _ = frame.shape
    
    # 4. Initialize the YuNet Face Detector
    detector = cv2.FaceDetectorYN.create(
        model=model_path,
        config="",
        input_size=(w, h),
        score_threshold=0.7 # Only detect confident faces
    )
    
    print("Webcam active. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # 5. Detect Faces
        # The detect function returns (status, faces)
        _, faces = detector.detect(frame)
        
        if faces is not None:
            # We will process the first face found in the frame
            main_face = faces[0]
            
            # Perform alignment and show it in its own live window
            aligned_face = align_face(frame, main_face)
            cv2.imshow("Aligned Face (112x112)", aligned_face)
            
            # 6. Draw Bounding Box and 5 Points on the main frame
            for face in faces:
                # Bounding box is the first 4 values
                box = list(map(int, face[:4]))
                cv2.rectangle(frame, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), (0, 255, 0), 2)
                
                # Landmarks are the next 10 values (5 pairs of x,y)
                for i in range(5):
                    px = int(face[4 + i*2])
                    py = int(face[5 + i*2])
                    cv2.circle(frame, (px, py), 3, (0, 0, 255), -1)
                    
        # Stream the main webcam feed
        cv2.imshow("Webcam Live", frame)
        
        # Break the loop if the user presses 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()