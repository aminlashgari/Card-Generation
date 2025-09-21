
# from tensorflow.keras.models import load_model
import numpy as np
import time
import webbrowser
import os
import sys
import cv2 as cv
from ultralytics import YOLO
from parser import parser_variables as parse_var
import tensorflow as tf
from numba import cuda
import requests


def main():
    delay = 20
    # Unpacking parser_variables:
    model_path, feed_source, min_thresh, user_res, record, id_card = parse_var()

    if (not os.path.exists(model_path)):
        print("Error: Model Path not found!!")
        sys.exit(1)

    # Loading the model, and labels mapping
    def load_model_face():

        model = YOLO(model=model_path)
        labels = model.names
        model.fuse()

        return model

    # gender_model
    def load_model_gender():

        model_path = r'/content/drive/MyDrive/Auto_ID_Generator/best_gender_model.h5'
        model = tf.keras.models.load_model(model_path)
        # model = load_model(model_path)
        return model

    feeder_img_samples = ['.jpg', '.JPG', '.jpeg',
                          '.png', '.PNG', '.bmp', '.BMP', '.webp', '.dng']
    feeder_vid_samples = ['.mp4', '.mkv',
                          '.wmv', '.avi', '.mov', '.GIF' '.gif', '.webm']

    base = os.path.basename(feed_source)
    rt, ext = os.path.splitext(base)
    isVid = isImg = isUrl = False

    def check_veracity(src):
        nonlocal isVid
        nonlocal isImg
        nonlocal isUrl
        url = src
        try:
            # Make a request to the website
            response = requests.get(url)

            # Check if the response status code is OK (200)
            if response.status_code == 200:
                isUrl = webbrowser.open(url)

        except requests.exceptions.RequestException as e:
            isUrl = False

        if ext in feeder_img_samples:
            isImg = True

        if ext in feeder_vid_samples:
            isVid = True

        if not isVid and not isImg and not isUrl:
            sys.exit(
                f"Not a valid extension.\n _________Valid Choices_________\n{' '.join(img_ext for img_ext in feeder_img_samples)}\n{' '.join(vid_ext for vid_ext in feeder_vid_samples)}")

    if user_res:
        resW, resH = int(user_res.split('x')[0]), int(
            user_res.split('x')[1])
        record_file = 'test_demo.mp4'
        record_fps = 30
        recorder = cv.VideoWriter(record_file, cv.VideoWriter_fourcc(
            *'MJPG'), record_fps, frameSize=(resW, resH))

    def predict(frame, start_pt=None):
        frame_org = frame.copy()
        key = cv.waitKey(delay) & 0xFF
        classes_gender = ['Male', 'Female']
        # Setting constraints for threshold(valid thresh)
        if min_thresh > 0.99 or min_thresh < 0.01:
            sys.exit(f"Not a valid threshold\n It has to be between 0.01 and 0.99")

        model_face = load_model_face()
        results = model_face(source=frame, conf=min_thresh, save=False,
                             max_det=10, stream=True, verbose=True)

        model_gender = load_model_gender()

        def plot_bbox():
            xyxys = []
            cofindences = []
            class_ids = []

            # Extract detection:
            for idx, result in enumerate(results):
                bboxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                cls = result.boxes.cls.cpu().numpy()
                xyxys.append(bboxes)
                cofindences.append(scores)
                class_ids.append(cls)
                if isImg:
                    # Only single face is evaluated(not multiple, thus it may render errors)
                    img_org = cv.imread(frame, cv.IMREAD_UNCHANGED)
                    img_cpy = img_org.copy()
                    (x1, y1, x2, y2) = bboxes[0].astype(np.uint)

                    img_cpy = cv.cvtColor(img_cpy, cv.COLOR_BGR2GRAY)
                    img_cpy = cv.resize(img_cpy, (100, 100))
                    img_cpy = np.expand_dims(img_cpy, axis=0)
                    pred = model_gender(img_cpy)
                    preds_true = [np.argmax(i) for i in pred]
                    print("pred for image:", classes_gender[preds_true[0]])
                    print(pred)
                    img_crop = img_org[y1: y2, x1: x2]
                    result.show()

                    cv.imshow("cropped Img", img_crop)
                    cv.waitKey(delay * 300)  # delay of 6secs
                    cv.destroyAllWindows()
                    sys.exit(0)

                for i in range(len(bboxes)):
                    (x1, y1, x2, y2), score, cl = bboxes[i], scores[i], cls[i]

                    if score >= min_thresh:
                        cv.putText(frame, f"Face {score:.4f}", (int(x1), int(
                            y1) - 5), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                        cv.rectangle(frame, (int(x1), int(y1)), (int(
                            x2), int(y2)), (255, 0, 0), 2)
                        if isVid or isUrl:
                            cv.putText(
                                frame, f"Number of Faces: {len(bboxes)}", (
                                    10, 20), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), thickness=2)
                            if len(bboxes) > 1:
                                cv.putText(
                                    frame, f"Only 1 face in a frame", (10, 50), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), thickness=2)
                            if len(bboxes) == 1 and id_card is not None:
                                # id_card
                                img_cpy = frame.copy()
                                img_cpy = cv.cvtColor(
                                    img_cpy, cv.COLOR_BGR2GRAY)
                                img_cpy = cv.resize(img_cpy, (100, 100))
                                img_cpy = np.expand_dims(img_cpy, axis=0)
                                pred = model_gender(img_cpy)
                                preds_true = [np.argmax(i) for i in pred]
                                # print("pred for image:", classes_gender[preds_true[0]])
                                cv.putText(frame, "Press Y(y) to get a id card", (10, 50),
                                           cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), thickness=2)
                                if key == ord('y') or key == ord('Y'):
                                    (x1, y1, x2, y2) = bboxes[i].astype(
                                        np.uint)
                                    img_crop = frame_org[y1: y2, x1: x2]
                                    # pdf_id(img_crop, preds_true[0], 11, id_card)
                                    pdf_id(
                                        img_crop, classes_gender[preds_true[0]], 11, id_card)
                                    # cv.imwrite("smp_test.png", img_crop)

                        frame_resized = cv.resize(frame, None, fx=0.75, fy=0.75,
                                                  interpolation=cv.INTER_CUBIC)
                        if user_res:
                            frame_resized = cv.resize(
                                frame, (resW, resH), interpolation=cv.INTER_CUBIC)

                        cv.imshow("frame", frame_resized)

                        # Quit: Press q or Q
                        if key == ord('q') or key == ord('Q'):
                            # recorder.release()
                            sys.exit(0)
                        # Pause: Press p or P
                        if key == ord('p') or key == ord('P'):
                            cv.waitKey()
                        # Save: Press s or S
                        if key == ord('s') or key == ord('S'):
                            cv.imwrite('single_frame.png', frame)

            if record:
                recorder.write(frame_resized)
                if not user_res:
                    print("Please specify resolution to record video at.")
                    sys.exit(0)

                if ext not in feeder_vid_samples:
                    if not isUrl:
                        print(
                            "Recording is only valid for videos, and camera sources")
                        sys.exit(0)
        plot_bbox()

    # isFinal = False

    check_veracity(feed_source)
    if isImg:
        predict(feed_source)

    if not isImg:
        if isUrl:
            capture = cv.VideoCapture(feed_source + f"/video")
        else:
            capture = cv.VideoCapture(feed_source)

        while capture is not None:
            isTrue, frame = capture.read()

            if isTrue:
                predict(frame)

            else:
                msg_end = (
                    "-" * 60) + f"\nProblem in frame reading!!\nOr source closed: {feed_source}\n" + ("-" * 60)
                sys.exit(msg_end)

        capture.release()
        cv.destroyAllWindows()


def pdf_id(photo, gender, age, card_dest):
    # valid_gender = ['Male', 'Female']
    # valid_age = [i for i in range(10, 80)]
    # photo = isinstance(photo, np.ndarray)
    # print(age)
    print(gender)
    print(card_dest)
    # if photo:
    cv.imshow("id_img", photo)
    cv.imwrite('smp1.jpg', photo)
    cv.waitKey(1500)
    cv.destroyAllWindows()
    # else:
    #     sys.exit("problem")


if __name__ == "__main__":

    devices = tf.config.list_physical_devices('GPU')
    if devices:
        for gpu in devices:
            tf.config.experimental.set_virtual_device_configuration(
                # 4GB of VRam allocation
                gpu, [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=4096)])
    else:
        devices = '/CPU:0'  # its cpu actually

    msg_rpt = "_" * 80 + f"\nUsing {devices}\n" + "_" * 80
    print(msg_rpt)

    try:
        main()
    finally:
        # gpu memoray clean up
        try:
            device = cuda.get_current_device()
            device.reset()
        except Exception as err:
            print("Failed to reset GPU: ", err)
