import os
import urllib.request
import cv2
import mediapipe as mp
import numpy as np
import time
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles
from PIL import Image, ImageDraw, ImageFont

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Thank you Google research
model = "pose_landmarker_full.task"
url = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task")
if not os.path.exists(model):
    urllib.request.urlretrieve(url, model)

smooth_x = None
smooth_y = None

def draw_nametag(username, font_path, font_size=32):
    font = ImageFont.truetype(font_path, font_size)
    left, top, right, bottom = font.getbbox(username)
    text_w = right - left
    text_h = bottom - top

    pad = 12
    my_tag = Image.new("RGB", (text_w + pad + 8, text_h + 4), (0, 0, 0))
    draw = ImageDraw.Draw(my_tag)
    draw.text((pad - left, pad - top), username, font=font, fill=(255, 255, 255))

    return np.array(my_tag)


def draw_landmarks_on_image(rgb_image, detection_result):
    global smooth_x, smooth_y
    pose_landmarks_list = detection_result.pose_landmarks
    annotated_image = np.copy(rgb_image)

    pose_landmark_style = drawing_styles.get_default_pose_landmarks_style()
    pose_connection_style = drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2)

    for pose_landmarks in pose_landmarks_list:
        '''drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=pose_landmarks,
            connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=pose_landmark_style,
            connection_drawing_spec=pose_connection_style)'''
        height, width = annotated_image.shape[0:2]
        visible_marks = []
        for landmark in pose_landmarks[0:11]:
            if landmark.visibility > 0.5:
                visible_marks.append(landmark)

        list_of_x_pos = []
        list_of_y_pos = []
        for landmark in visible_marks:
            list_of_x_pos.append(landmark.x * width)
            list_of_y_pos.append(landmark.y * height)

        left = int(min(list_of_x_pos))
        right = int(max(list_of_x_pos))
        bottom = int(max(list_of_y_pos))
        top = int(min(list_of_y_pos))
        width_of_box = (right-left)

        center_x = int(pose_landmarks[0].x * width)
        center_y = top-int(width_of_box*1.3)

        if smooth_x is None:
            smooth_x, smooth_y = center_x, center_y
        else:
            if abs(center_x - smooth_x) > 4:
                smooth_x = 0.8 * smooth_x + 0.2 * center_x
            if abs(center_y - smooth_y) > 4:
                smooth_y = 0.8 * smooth_y + 0.2 * center_y
        center_x, center_y = int(smooth_x), int(smooth_y)

        # cv2.rectangle(annotated_image, (left, center_y), (right, bottom), (255, 0, 0), 3)
        # cv2.circle(annotated_image, (center_x, center_y), radius=0, color=(0, 0, 255), thickness=100)

        max_w = 400 
        new_w = min(max(int(width_of_box * 1.5), 1), max_w)
        new_h = max(int(new_w * base_tag.shape[0] / base_tag.shape[1]), 1)
        s_img = cv2.resize(base_tag, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        s_h, s_w = s_img.shape[:2]
        s_h, s_w = s_img.shape[:2]

        x1 = center_x - s_w // 2
        y1 = center_y - s_h // 2
        x2 = x1 + s_w
        y2 = y1+ s_h

        if x1 >= 0 and y1 >= 0 and x1+s_w <= width and y1+s_h <= height:
            blended = cv2.addWeighted(s_img, 0.6, annotated_image[y1:y2, x1:x2], 0.4, 0)
            annotated_image[y1:y2, x1:x2] = np.where(s_img.any(axis=2, keepdims=True), s_img, blended)

    return annotated_image

model_path = "pose_landmarker_full.task"

video_capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO
)
landmarker = vision.PoseLandmarker.create_from_options(options)

start = time.time()
base_tag = draw_nametag("WashingtonFan56", "Minecraftia-Regular.ttf")

while video_capture.isOpened():
    # Read the frame, if no return then close
    ret, frame = video_capture.read()
    if not ret:
        break

    color_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=color_frame)
    detection_result = landmarker.detect_for_video(mp_image, int((time.time() - start) * 1000))
    if detection_result:
        annotated_image = draw_landmarks_on_image(mp_image.numpy_view(), detection_result)
        cv2.imshow("make no mistakes pt3", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))

    # Show the image, if q is pressed then close the tab
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
