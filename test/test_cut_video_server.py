# /Users/zg/PycharmProjects/TransNetV2/test/test_cut_video_server.py
# -*- coding: utf-8 -*-
"""
Time:     2025/6/9 (实际时间)
Author:   ZhaoQi Cao(Clara) & Gemini Code Assist
Version:  V 2.2 # Add a dummy data field along with the file upload
File:     test_cut_video_server.py
date:     2025/6/9 (实际日期)
Describe: Client script to upload videos to Nuclio for TransNetV2 inference.
"""
import os
import subprocess
import argparse
import cv2
import logging
from pathlib import Path
from tqdm import tqdm
import shutil
import time
import sys
import json
import requests  # 确保已导入
import mimetypes  # For guessing content type

# --- 日志配置 (与之前相同) ---
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']


def find_video_files(input_dir, output_dir_to_skip=None):
    video_files = []
    logger.info(f"Searching for video files in: {input_dir}")
    normalized_output_skip_path = None
    if output_dir_to_skip:
        normalized_output_skip_path = os.path.normpath(os.path.abspath(output_dir_to_skip))

    for root, dirs, files_in_dir in os.walk(input_dir):  # Renamed 'files' to 'files_in_dir'
        current_root_abs = os.path.normpath(os.path.abspath(root))
        if normalized_output_skip_path and current_root_abs.startswith(normalized_output_skip_path):
            logger.debug(f"Skipping scan of output directory: {root}")
            dirs[:] = []
            continue
        for file_in_list in files_in_dir:
            if file_in_list.startswith('.'):
                continue
            if any(file_in_list.lower().endswith(ext) for ext in SUPPORTED_VIDEO_EXTENSIONS):
                video_files.append(os.path.join(root, file_in_list))
    logger.info(f"Found {len(video_files)} video file(s).")
    return video_files


def run_transnet_inference_nuclio_upload(video_path, nuclio_url, working_directory):
    """
    Uploads a video file to a Nuclio endpoint for TransNetV2 inference.
    Receives scene data and writes it to a '.scenes.txt' file.
    Returns the path to the '.scenes.txt' file and total frames from Nuclio.
    """
    original_video_filename = os.path.basename(video_path)
    base_name = os.path.splitext(original_video_filename)[0]
    scenes_file_path = os.path.join(working_directory, f"{base_name}.scenes.txt")

    logger.info(f"Uploading video '{original_video_filename}' to Nuclio for inference: {nuclio_url}")

    try:
        with open(video_path, 'rb') as f_video:
            # 'video_file' 是服务端 handler 期望的表单字段名
            generic_filename_for_request = "video.mp4"  # Simple ASCII filename

            # Dummy data field
            dummy_data = {'info': 'test_upload'}

            logger.debug(
                f"Uploading (original: '{original_video_filename}') with part filename '{generic_filename_for_request}'. "
                f"Letting 'requests' library infer Content-Type for the file part. Adding dummy data: {dummy_data}")

            # Pass a 2-tuple (filename, file_object) to let requests infer Content-Type.
            files = {'video_file': (generic_filename_for_request, f_video)}

            # Send both files and data
            response = requests.post(nuclio_url, files=files, data=dummy_data, timeout=3600)

        response.raise_for_status()

        result = response.json()
        scenes_data = result.get('scenes')
        total_frames_nuclio = result.get('total_frames_in_video')

        server_reported_filename = result.get('original_filename')
        if server_reported_filename:
            logger.info(f"Server processed file under the name: '{server_reported_filename}'")

        if scenes_data is None:
            logger.error(
                f"Nuclio response for {original_video_filename} (sent as {generic_filename_for_request}) "
                f"did not contain 'scenes' data. Response: {result}")
            return None, None

        with open(scenes_file_path, 'w', encoding='utf-8') as f_scenes:
            for start_frame, end_frame in scenes_data:
                f_scenes.write(f"{start_frame} {end_frame}\n")

        logger.info(
            f"Successfully received and wrote scenes from Nuclio for {original_video_filename} "
            f"(sent as {generic_filename_for_request}) to {scenes_file_path}")
        return scenes_file_path, total_frames_nuclio

    except requests.exceptions.Timeout:
        logger.error(f"Nuclio request timed out for {original_video_filename} after 3600 seconds.")
        return None, None
    except requests.exceptions.RequestException as e:
        logger.error(f"Nuclio request failed for {original_video_filename}: {e}")
        if hasattr(e, 'response') and e.response is not None:
            logger.error(f"Nuclio response content: {e.response.text}")
        return None, None
    except json.JSONDecodeError:
        logger.error(
            f"Failed to decode JSON response from Nuclio for {original_video_filename}. Response: {response.text if 'response' in locals() else 'No response object'}")
        return None, None
    except FileNotFoundError:
        logger.error(f"Video file not found locally for upload: {video_path}")
        return None, None
    except Exception as e:
        logger.error(f"An unexpected error occurred during Nuclio inference for {original_video_filename}: {e}",
                     exc_info=True)
        return None, None


# --- get_total_frames function (no changes) ---
def get_total_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Could not open video: {video_path}")
        return None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return total_frames


# --- parse_scenes_file function (no changes) ---
def parse_scenes_file(scenes_file_path, total_frames_from_video):
    if not os.path.exists(scenes_file_path):
        logger.error(f"Scenes file not found for parsing: {scenes_file_path}")
        return []
    shots = []
    try:
        with open(scenes_file_path, 'r', encoding='utf-8') as f:
            for line_number, line in enumerate(f, 1):
                stripped_line = line.strip()
                if not stripped_line: continue
                parts = stripped_line.split()
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    start_frame, end_frame = int(parts[0]), int(parts[1])
                    if start_frame < 0:
                        logger.warning(
                            f"Invalid start_frame {start_frame} < 0 in {scenes_file_path} line {line_number}. Clamping to 0.")
                        start_frame = 0
                    if total_frames_from_video > 0:
                        if end_frame >= total_frames_from_video:
                            logger.warning(
                                f"End_frame {end_frame} from scenes file is >= total_frames {total_frames_from_video} in {scenes_file_path} line {line_number}. Clamping to {total_frames_from_video - 1}.")
                            end_frame = total_frames_from_video - 1
                    elif total_frames_from_video == 0:
                        if not (start_frame == 0 and end_frame == 0):
                            logger.warning(
                                f"Invalid frame {start_frame}-{end_frame} for video with 0 total_frames in {scenes_file_path} line {line_number}. Skipping shot.")
                            continue
                    if start_frame > end_frame:
                        logger.warning(
                            f"Invalid shot (start_frame {start_frame} > end_frame {end_frame}) in {scenes_file_path} line {line_number} after clamping. Skipping shot.")
                        continue
                    shots.append((start_frame, end_frame))
                else:
                    logger.warning(
                        f"Malformed line in scenes file '{scenes_file_path}' line {line_number}: '{stripped_line}'.")
    except Exception as e:
        logger.error(f"Error reading or parsing scenes file {scenes_file_path}: {e}", exc_info=True)
        return []
    if not shots and total_frames_from_video is not None and total_frames_from_video > 0:
        logger.warning(
            f"No valid shots from scenes file: {scenes_file_path}. Assuming single shot for the entire video.")
        shots.append((0, total_frames_from_video - 1))
    else:
        shots.sort(key=lambda x: x[0])
        logger.info(f"Detected {len(shots)} shots for {os.path.basename(scenes_file_path)}: {shots}")
    return shots


# --- cut_video_into_shots function (no changes) ---
def cut_video_into_shots(video_path, shots, video_output_dir, padding_ms=500,
                         hwaccel=None, video_codec_gpu=None):
    video_basename = Path(video_path).stem
    logger.info(f"Starting to cut {len(shots)} shots for video: {video_basename}, REDUCING each end by {padding_ms}ms.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Could not open video {video_path} for properties. Skipping cutting.")
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    video_total_frames_cv = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # Frames from local cv2
    cap.release()

    if not fps or fps <= 0:
        logger.error(f"Could not determine valid FPS ({fps}) for {video_path}. Skipping reduction cut.")
        return
    if video_total_frames_cv == 0:
        logger.error(f"Video {video_path} has 0 frames (cv2). Skipping cutting.")
        return

    reduction_frames = round(padding_ms / 1000 * fps)
    shot_cut_times = []

    for i, (start_frame, end_frame) in enumerate(tqdm(shots, desc=f"Cutting shots for {video_basename}", unit="shot")):
        shot_cut_start_time = time.perf_counter()
        start_frame, end_frame = int(start_frame), int(end_frame)
        target_start_frame, target_end_frame = start_frame + reduction_frames, end_frame - reduction_frames

        if target_end_frame < target_start_frame:
            logger.warning(
                f"Shot {i + 1} ({start_frame}-{end_frame}) too short for {padding_ms}ms reduction. Skipping.")
            continue

        final_start_frame = max(0, min(target_start_frame, video_total_frames_cv - 1))
        final_end_frame = max(0, min(target_end_frame, video_total_frames_cv - 1))

        if final_end_frame < final_start_frame:
            logger.warning(
                f"Shot {i + 1} ({start_frame}-{end_frame}) invalid after reduction/clamping: ({final_start_frame}-{final_end_frame}). Skipping.")
            continue

        output_shot_filename = f"{video_basename}_shot_{i + 1:03d}.mp4"
        output_shot_path = os.path.join(video_output_dir, output_shot_filename)
        logger.debug(
            f"Cutting shot {i + 1}: original ({start_frame}-{end_frame}), reduced ({final_start_frame}-{final_end_frame}) -> {output_shot_path}")

        ffmpeg_command = ["ffmpeg"]
        if hwaccel: ffmpeg_command.extend(["-hwaccel", hwaccel])
        ffmpeg_command.extend(["-loglevel", "error", "-i", video_path])
        select_filter_vf = f"select='between(n,{final_start_frame},{final_end_frame})',setpts=PTS-STARTPTS"
        select_filter_af = f"aselect='between(n,{final_start_frame},{final_end_frame})',asetpts=PTS-STARTPTS"
        ffmpeg_command.extend(["-vf", select_filter_vf, "-af", select_filter_af])

        if video_codec_gpu:
            ffmpeg_command.extend(["-c:v", video_codec_gpu])
            if "videotoolbox" in video_codec_gpu:
                ffmpeg_command.extend(["-b:v", "8M"])
            elif "nvenc" in video_codec_gpu:
                ffmpeg_command.extend(["-preset", "fast", "-cq", "23"])
        else:
            ffmpeg_command.extend(["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23"])
        ffmpeg_command.extend(["-c:a", "aac", "-y", output_shot_path])
        logger.debug(f"Executing ffmpeg command: {' '.join(ffmpeg_command)}")

        process = None
        try:
            process = subprocess.Popen(ffmpeg_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout_bytes, stderr_bytes = process.communicate(timeout=300)
            if process.returncode != 0:
                logger.error(
                    f"ffmpeg failed for {output_shot_filename} (RC: {process.returncode}):\nSTDERR: {stderr_bytes.decode(errors='ignore')}\nSTDOUT: {stdout_bytes.decode(errors='ignore')}")
            else:
                logger.info(f"Successfully created {output_shot_filename}")
                if stderr_bytes.decode(errors='ignore').strip():
                    logger.warning(
                        f"FFMPEG STDERR (on success for {output_shot_filename}): {stderr_bytes.decode(errors='ignore').strip()}")
        except subprocess.TimeoutExpired:
            logger.error(f"ffmpeg timed out for shot {output_shot_filename}.")
            if process: process.kill()
        except Exception as e:
            logger.error(f"Exception during ffmpeg for {output_shot_filename}: {e}", exc_info=True)

        shot_cut_end_time = time.perf_counter()
        shot_cut_times.append(shot_cut_end_time - shot_cut_start_time)

    if shot_cut_times:
        avg_shot_time = sum(shot_cut_times) / len(shot_cut_times)
        logger.info(
            f"Average time per shot cut for {video_basename}: {avg_shot_time:.2f}s. Total: {sum(shot_cut_times):.2f}s.")
    logger.info(f"Finished cutting shots for video: {video_basename}")


# --- main execution block (no changes) ---
if __name__ == "__main__":
    overall_start_time = time.perf_counter()

    parser = argparse.ArgumentParser(
        description="Uploads videos to Nuclio for TransNetV2 inference and then cuts them locally.")
    parser.add_argument("input_source", help="Path to a directory containing video files to process.")
    parser.add_argument("--nuclio_url", default="http://192.168.10.158:32780/",
                        help="URL of the TransNetV2 Nuclio function endpoint (e.g., http://<nuclio-ip>:<port>/project/function).")
    parser.add_argument("--output_dir", default="./r_video_cuts_from_nuclio",
                        help="Base directory to output processed videos.")
    parser.add_argument("--log_file", default="video_processing_client_log.txt", help="Path to the log file.")
    parser.add_argument("--padding_ms", type=int, default=500,
                        help="Amount in ms to REDUCE from start/end of each shot. Default 500ms.")
    parser.add_argument("--hwaccel", default=None, help="ffmpeg hardware acceleration for DECODING.")
    parser.add_argument("--video_codec_gpu", default=None, help="GPU video ENCODER for ffmpeg.")

    args = parser.parse_args()

    log_file_path = args.log_file
    log_dir = os.path.dirname(log_file_path)
    if log_dir and not os.path.exists(log_dir):
        try:
            os.makedirs(log_dir, exist_ok=True)
        except OSError as e:
            if not os.path.isdir(log_dir): logger.error(f"Failed to create log directory {log_dir}: {e}")
    for handler_instance in logger.handlers[:]:
        if isinstance(handler_instance, logging.FileHandler):
            logger.removeHandler(handler_instance)
            handler_instance.close()
    try:
        file_handler = logging.FileHandler(log_file_path, encoding='utf-8', mode='a')
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                                      datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        logger.error(f"Failed to set up file logging to {log_file_path}: {e}. Logging to console only.")

    logger.info("Video Processing Client (with Nuclio Upload) Started.")
    logger.info(f"Arguments: {args}")

    timings = {
        "total_script_time": 0, "find_video_files_time": 0, "videos_processed": 0,
        "per_video_processing_times": [], "get_total_frames_times": [],
        "run_transnet_inference_times": [], "parse_scenes_file_times": [],
        "cut_video_into_shots_times": []
    }

    if not os.path.exists(args.input_source):
        logger.error(f"Input source directory does not exist: {args.input_source}")
        sys.exit(1)
    if not args.nuclio_url:
        logger.error(f"Nuclio URL (--nuclio_url) is required.")
        sys.exit(1)

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        logger.info(f"Created base output directory: {args.output_dir}")

    find_files_start_time = time.perf_counter()
    video_files = find_video_files(args.input_source, output_dir_to_skip=args.output_dir)
    timings["find_video_files_time"] = time.perf_counter() - find_files_start_time
    logger.info(f"Time for find_video_files: {timings['find_video_files_time']:.2f}s.")

    if not video_files:
        logger.warning("No video files found to process.")
    else:
        logger.info(f"Processing {len(video_files)} video(s) by uploading to Nuclio: {args.nuclio_url}")
        if args.hwaccel: logger.info(f"Using ffmpeg DECODING hardware acceleration: {args.hwaccel}")
        if args.video_codec_gpu: logger.info(f"Using GPU video ENCODER for ffmpeg: {args.video_codec_gpu}")

    for video_path in video_files:
        video_processing_start_time = time.perf_counter()
        try:
            video_basename = Path(video_path).stem
            logger.info(f"--- Starting processing for video: {video_path} ---")

            video_processing_dir = os.path.join(args.output_dir, f"{video_basename}_scenes_temp")
            video_final_output_dir = os.path.join(args.output_dir, video_basename)
            os.makedirs(video_processing_dir, exist_ok=True)
            os.makedirs(video_final_output_dir, exist_ok=True)

            logger.info(f"Cleaning up existing shots in {video_final_output_dir}")
            for item in os.listdir(video_final_output_dir):
                if item.startswith(f"{video_basename}_shot_") and item.endswith(".mp4"):
                    try:
                        os.remove(os.path.join(video_final_output_dir, item))
                    except OSError as e:
                        logger.warning(f"Could not remove old shot {item}: {e}")

            get_frames_start_time = time.perf_counter()
            total_frames_cv2 = get_total_frames(video_path)
            get_frames_time = time.perf_counter() - get_frames_start_time
            timings["get_total_frames_times"].append(get_frames_time)
            logger.info(f"Time for get_total_frames (local cv2) for {video_basename}: {get_frames_time:.2f}s.")

            if total_frames_cv2 is None or total_frames_cv2 <= 0:
                logger.error(f"Cannot process {video_path}: no frames ({total_frames_cv2}) or unreadable. Skipping.")
                continue
            logger.info(f"Total frames (local cv2) in {os.path.basename(video_path)}: {total_frames_cv2}")

            transnet_start_time = time.perf_counter()
            scenes_file, total_frames_nuclio = run_transnet_inference_nuclio_upload(
                video_path, args.nuclio_url, video_processing_dir
            )
            transnet_time = time.perf_counter() - transnet_start_time
            timings["run_transnet_inference_times"].append(transnet_time)
            logger.info(f"Time for Nuclio TransNet inference (with upload) for {video_basename}: {transnet_time:.2f}s.")
            if total_frames_nuclio is not None:
                logger.info(f"Total frames reported by Nuclio/TransNet for {video_basename}: {total_frames_nuclio}")

            if scenes_file is None:
                logger.error(f"Failed to get scenes file from Nuclio for {video_path}. Skipping.")
                if os.path.exists(video_processing_dir): shutil.rmtree(video_processing_dir)
                continue

            parse_scenes_start_time = time.perf_counter()
            shots = parse_scenes_file(scenes_file, total_frames_cv2)
            parse_scenes_time = time.perf_counter() - parse_scenes_start_time
            timings["parse_scenes_file_times"].append(parse_scenes_time)
            logger.info(f"Time for parse_scenes_file for {video_basename}: {parse_scenes_time:.2f}s.")

            if not shots:
                logger.warning(f"No shots to cut for {video_path}. Skipping cutting.")
            else:
                cut_video_start_time = time.perf_counter()
                cut_video_into_shots(video_path, shots, video_final_output_dir,
                                     args.padding_ms, args.hwaccel, args.video_codec_gpu)
                cut_video_time = time.perf_counter() - cut_video_start_time
                timings["cut_video_into_shots_times"].append(cut_video_time)
                logger.info(f"Time for cut_video_into_shots for {video_basename}: {cut_video_time:.2f}s.")

            if os.path.exists(video_processing_dir):
                shutil.rmtree(video_processing_dir)
                logger.info(f"Cleaned up temporary scenes directory: {video_processing_dir}")

            video_processing_time = time.perf_counter() - video_processing_start_time
            timings["per_video_processing_times"].append(video_processing_time)
            logger.info(f"--- Finished processing for video: {video_path}. Time: {video_processing_time:.2f}s ---")
            timings["videos_processed"] += 1
        except Exception as e:
            logger.error(f"Unexpected error processing {video_path}: {e}", exc_info=True)
            video_processing_time = time.perf_counter() - video_processing_start_time
            timings["per_video_processing_times"].append(video_processing_time)
            logger.info(f"--- Partial processing for {video_path} before error. Time: {video_processing_time:.2f}s ---")

    overall_end_time = time.perf_counter()
    timings["total_script_time"] = overall_end_time - overall_start_time

    logger.info("--- BENCHMARK SUMMARY (NUCLIO UPLOAD) ---")
    logger.info(f"Total script execution time: {timings['total_script_time']:.2f} seconds.")
    logger.info(f"Time for finding video files: {timings['find_video_files_time']:.2f} seconds.")
    logger.info(f"Number of videos processed: {timings['videos_processed']}")
    if timings["get_total_frames_times"] and timings["videos_processed"] > 0:
        avg_get_frames = sum(timings["get_total_frames_times"]) / len(timings["get_total_frames_times"])
        logger.info(f"Average time for get_total_frames (local) per video: {avg_get_frames:.2f} seconds.")
    if timings["run_transnet_inference_times"] and timings["videos_processed"] > 0:
        avg_transnet = sum(timings["run_transnet_inference_times"]) / len(timings["run_transnet_inference_times"])
        logger.info(f"Average time for run_transnet_inference (Nuclio Upload) per video: {avg_transnet:.2f} seconds.")
    if timings["parse_scenes_file_times"] and timings["videos_processed"] > 0:
        avg_parse_scenes = sum(timings["parse_scenes_file_times"]) / len(timings["parse_scenes_file_times"])
        logger.info(f"Average time for parse_scenes_file per video: {avg_parse_scenes:.2f} seconds.")
    if timings["cut_video_into_shots_times"] and timings["videos_processed"] > 0:
        avg_cut_video = sum(timings["cut_video_into_shots_times"]) / len(timings["cut_video_into_shots_times"])
        logger.info(f"Average time for cut_video_into_shots per video: {avg_cut_video:.2f} seconds.")
    if timings["per_video_processing_times"] and timings["videos_processed"] > 0:
        avg_per_video = sum(timings["per_video_processing_times"]) / timings["videos_processed"]
        logger.info(f"Average total processing time per video: {avg_per_video:.2f} seconds.")
    logger.info("All processing complete.")
