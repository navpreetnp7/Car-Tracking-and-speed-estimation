import os
# comment out below line to enable tensorflow logging outputs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import time
import tensorflow as tf
physical_devices = tf.config.experimental.list_physical_devices('GPU')
if len(physical_devices) > 0:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
from absl import app, flags, logging
from absl.flags import FLAGS
import core.utils as utils
from core.yolov4 import filter_boxes
from tensorflow.python.saved_model import tag_constants
from core.config import cfg
import cv2
import numpy as np
from core.speed import SpeedEstimator
import matplotlib.pyplot as plt
# deep sort imports
from deep_sort import preprocessing, nn_matching
from deep_sort.detection import Detection
from deep_sort.tracker import Tracker
from tools import generate_detections as gdet
flags.DEFINE_string('framework', 'tf', 'inference framework: tf or tflite')
flags.DEFINE_string('weights', './checkpoints/yolov4-416',
                    'path to weights file')
flags.DEFINE_integer('size', 416, 'resize images to')
flags.DEFINE_boolean('tiny', False, 'yolo or yolo-tiny')
flags.DEFINE_string('model', 'yolov4', 'yolov3 or yolov4')
flags.DEFINE_string('video', './data/video/test.mp4', 'path to input video or set to 0 for webcam')
flags.DEFINE_string('output', None, 'path to output video')
flags.DEFINE_string('output_format', 'XVID', 'four-character codec used by VideoWriter')
flags.DEFINE_float('iou', 0.45, 'iou threshold')
flags.DEFINE_float('score', 0.50, 'score threshold')
flags.DEFINE_boolean('dont_show', False, 'dont show video output')
flags.DEFINE_boolean('info', False, 'show detailed info of tracked objects')
flags.DEFINE_boolean('count', False, 'count objects being tracked on screen')

def main(_argv):
    # Definition of the parameters
    max_cosine_distance = 0.4
    nn_budget = None
    nms_max_overlap = 1.0

    input_size = FLAGS.size
    if input_size <= 0 or input_size % 32 != 0:
        raise ValueError("size must be a positive multiple of 32")
    if not 0.0 <= FLAGS.score <= 1.0 or not 0.0 <= FLAGS.iou <= 1.0:
        raise ValueError("score and iou thresholds must be between 0 and 1")
    if FLAGS.framework not in ('tf', 'tflite'):
        raise ValueError("framework must be 'tf' or 'tflite'")

    # initialize deep sort
    model_filename = 'model_data/mars-small128.pb'
    encoder = gdet.create_box_encoder(model_filename, batch_size=1)
    # calculate cosine distance metric
    metric = nn_matching.NearestNeighborDistanceMetric("cosine", max_cosine_distance, nn_budget)
    # initialize tracker
    tracker = Tracker(metric)

    # load configuration for object detector
    STRIDES, ANCHORS, NUM_CLASS, XYSCALE = utils.load_config(FLAGS)
    video_path = FLAGS.video

    # load tflite model if flag is set
    if FLAGS.framework == 'tflite':
        interpreter = tf.lite.Interpreter(model_path=FLAGS.weights)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        print(input_details)
        print(output_details)
    # otherwise load standard tensorflow saved model
    else:
        saved_model_loaded = tf.saved_model.load(FLAGS.weights, tags=[tag_constants.SERVING])
        infer = saved_model_loaded.signatures['serving_default']

    # begin video capture; numeric strings select a webcam index.
    source = int(video_path) if str(video_path).isdigit() else video_path
    vid = cv2.VideoCapture(source)
    if not vid.isOpened():
        vid.release()
        encoder.close()
        raise RuntimeError("Unable to open video source: {}".format(video_path))

    out = None
    width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = float(vid.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 30.0
        logging.warning("Source FPS unavailable; using %.1f FPS for speed estimates", source_fps)
    speed_estimator = SpeedEstimator(source_fps)

    # Validate output settings before processing frames.
    if FLAGS.output:
        if width <= 0 or height <= 0:
            vid.release()
            encoder.close()
            raise RuntimeError("Unable to determine input video dimensions")
        if len(FLAGS.output_format) != 4:
            vid.release()
            encoder.close()
            raise ValueError("output_format must be exactly four characters (e.g. XVID, mp4v)")
        output_dir = os.path.dirname(os.path.abspath(FLAGS.output))
        os.makedirs(output_dir, exist_ok=True)
        codec = cv2.VideoWriter_fourcc(*FLAGS.output_format)
        out = cv2.VideoWriter(FLAGS.output, codec, source_fps, (width, height))
        if not out.isOpened():
            out.release()
            vid.release()
            encoder.close()
            raise RuntimeError("Unable to create output video: {}".format(FLAGS.output))

    frame_num = 0
    class_names = utils.read_class_names(cfg.YOLO.CLASSES)
    allowed_classes = {'car'}
    cmap = plt.get_cmap('tab20b')
    colors = [cmap(i)[:3] for i in np.linspace(0, 1, 20)]
    # while video is running
    try:
        while True:
            return_value, frame = vid.read()
            if return_value:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                print('Video has ended or failed, try a different video format!')
                break
            frame_num +=1
            print('Frame #: ', frame_num)
            image_data = cv2.resize(frame, (input_size, input_size))
            image_data = image_data / 255.
            image_data = image_data[np.newaxis, ...].astype(np.float32)
            start_time = time.perf_counter()

            # run detections on tflite if flag is set
            if FLAGS.framework == 'tflite':
                interpreter.set_tensor(input_details[0]['index'], image_data)
                interpreter.invoke()
                pred = [interpreter.get_tensor(output_details[i]['index']) for i in range(len(output_details))]
                # run detections using yolov3 if flag is set
                if FLAGS.model == 'yolov3' and FLAGS.tiny == True:
                    boxes, pred_conf = filter_boxes(pred[1], pred[0], score_threshold=FLAGS.score,
                                                    input_shape=tf.constant([input_size, input_size]))
                else:
                    boxes, pred_conf = filter_boxes(pred[0], pred[1], score_threshold=FLAGS.score,
                                                    input_shape=tf.constant([input_size, input_size]))
            else:
                batch_data = tf.constant(image_data)
                pred_bbox = infer(batch_data)
                for key, value in pred_bbox.items():
                    boxes = value[:, :, 0:4]
                    pred_conf = value[:, :, 4:]

            boxes, scores, classes, valid_detections = tf.image.combined_non_max_suppression(
                boxes=tf.reshape(boxes, (tf.shape(boxes)[0], -1, 1, 4)),
                scores=tf.reshape(
                    pred_conf, (tf.shape(pred_conf)[0], -1, tf.shape(pred_conf)[-1])),
                max_output_size_per_class=50,
                max_total_size=50,
                iou_threshold=FLAGS.iou,
                score_threshold=FLAGS.score
            )

            # convert data to numpy arrays and slice out unused elements
            num_objects = valid_detections.numpy()[0]
            bboxes = boxes.numpy()[0]
            bboxes = bboxes[0:int(num_objects)]
            scores = scores.numpy()[0]
            scores = scores[0:int(num_objects)]
            classes = classes.numpy()[0]
            classes = classes[0:int(num_objects)]

            # Convert normalized YOLO boxes to clipped (x, y, width, height)
            # and remove degenerate boxes before appearance-feature extraction.
            original_h, original_w, _ = frame.shape
            bboxes = utils.format_boxes(bboxes, original_h, original_w)
            valid_boxes = (np.isfinite(bboxes).all(axis=1) &
                           (bboxes[:, 2] > 0) & (bboxes[:, 3] > 0))
            bboxes = bboxes[valid_boxes]
            scores = scores[valid_boxes]
            classes = classes[valid_boxes]
            num_objects = len(bboxes)

            keep = np.asarray([
                int(class_index) in class_names and
                class_names[int(class_index)] in allowed_classes
                for class_index in classes
            ], dtype=bool)
            bboxes = bboxes[keep]
            scores = scores[keep]
            names = np.asarray([
                class_names[int(class_index)] for class_index in classes[keep]
            ])
            count = len(names)
            if FLAGS.count:
                cv2.putText(frame, "Objects being tracked: {}".format(count),
                            (5, 35), cv2.FONT_HERSHEY_COMPLEX_SMALL, 2,
                            (0, 255, 0), 2)
                print("Objects being tracked: {}".format(count))

            # encode yolo detections and feed to tracker
            features = encoder(frame, bboxes)
            detections = [Detection(bbox, score, class_name, feature) for bbox, score, class_name, feature in zip(bboxes, scores, names, features)]

            # run non-maxima supression
            boxs = np.array([d.tlwh for d in detections])
            scores = np.array([d.confidence for d in detections])
            classes = np.array([d.class_name for d in detections])
            indices = preprocessing.non_max_suppression(boxs, classes, nms_max_overlap, scores)
            detections = [detections[i] for i in indices]

            # Call the tracker
            tracker.predict()
            tracker.update(detections)

            # update tracks
            active_track_ids = [track.track_id for track in tracker.tracks]
            speed_estimator.retain(active_track_ids)
            for track in tracker.tracks:
                if not track.is_confirmed() or track.time_since_update > 1:
                    continue

                bbox = track.to_tlbr()
                class_name = track.get_class()

            # calculate speed

                tracked_speed = speed_estimator.update(track.track_id, bbox, frame_num)

            # draw bbox on screen
                color = tuple(int(channel * 255) for channel in
                              colors[int(track.track_id) % len(colors)])
                cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), color, 2)
                cv2.rectangle(frame, (int(bbox[0]), int(bbox[1]-30)), (int(bbox[0])+(len(class_name)+len(str(track.track_id)))*17, int(bbox[1])), color, -1)
                #cv2.putText(frame, class_name + "-" + str(track.track_id),(int(bbox[0]), int(bbox[1]-10)),0, 0.75, (255,255,255),2)
                cv2.putText(frame, "{:.1f} px/s".format(tracked_speed),
                            (int(bbox[0]), max(15, int(bbox[1] - 10))),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            # if enable info flag then print details about each track
                if FLAGS.info:
                    print("Tracker ID: {}, Class: {}, Speed: {:.2f} px/s".format(
                        track.track_id, class_name, tracked_speed))

            # calculate frames per second of running detections
            elapsed = max(time.perf_counter() - start_time, 1e-9)
            fps = 1.0 / elapsed
            print("FPS: %.2f" % fps)
            result = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            if not FLAGS.dont_show:
                cv2.imshow("Output Video", result)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # if output flag is set, save video file
            if FLAGS.output:
                out.write(result)
    finally:
        vid.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
        try:
            encoder.close()
        except Exception:
            pass

if __name__ == '__main__':
    try:
        app.run(main)
    except SystemExit:
        pass
