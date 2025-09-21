
import tensorflow as tf
import argparse
import sys

# Define and parse user input arguments


def parser_variables():

    parser = argparse.ArgumentParser(
        description="Main mdule(Auto ID Generator)"
    )
    parser.add_argument(
        "--model", help="Path to YOLO model file (example: best.pt )", required=True)
    parser.add_argument(
        "--source", help='Image source, can be image file ("test.jpg"), \
                    image folder ("test_dir"), video file ("testvid.mp4"), index of USB camera ("usb0"), or index of Picamera ("picamera0"), URL: https://localhost.8080', required=True
    )
    parser.add_argument(
        "--thresh", help="Minimum confidence threshold for displaying detected objects (example: \"0.7\")", type=float, default=0.5)
    parser.add_argument(
        "--resolution", help="Resolution in WxH to display inference results at (example: \"680x480\")", default=None)
    parser.add_argument(
        "--record", help='Record results from video or webcam and save it as "demo1.avi". Must specify --resolution argument to record.', action='store_true')
    parser.add_argument(
        "--idcard", help="Generates the pdf format of the ID-card, provide a destination", default=None)

    args = parser.parse_args()

    # parse user inputs, and return the arguments as a tuple
    return [args.model, args.source, args.thresh, args.resolution, args.record, args.idcard]
