# -*- coding: utf-8 -*-
"""
Time:     2025/6/12 (Actual Date)
Author:   ZhaoQi Cao(Clara) & Gemini Code Assist
Version:  V 1.0
File:     process_videos_flexible_inference.py
Describe: Detects video transitions using either a local TransNetV2 model or a Nuclio server.
          Categorizes original videos into 'with_transitions' or 'without_transitions' folders.
          No video cutting is performed.
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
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
import requests

# --- Logging Configuration ---
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']


def find_video_files(input_dir, output_dir_to_skip=None):
    """
    Recursively finds all video files in the given directory,
    optionally skipping a specified output directory.
    """
    video_files = []
    logger.info(f"Searching for video files in: {input_dir}")
    normalized_output_skip_path = None
    if output_dir_to_skip:
        normalized_output_skip_path = os.path.normpath(os.path.abspath(output_dir_to_skip))

    for root, dirs, files_in_dir in os.walk(input_dir):
        current_root_abs = os.path.normpath(os.path.abspath(root))
        if normalized_output_skip_path and current_root_abs.startswith(normalized_output_skip_path):
            logger.debug(f"Skipping scan of output directory: {root}")
            dirs[:] = []
            continue
        for file_in_list in files_in_dir:
            if file_in_list.startswith('.'):  # Skip hidden files
                continue
            if any(file_in_list.lower().endswith(ext) for ext in SUPPORTED_VIDEO_EXTENSIONS):
                video_files.append(os.path.join(root, file_in_list))
    logger.info(f"Found {len(video_files)} video file(s).")
    return video_files


def get_total_frames_local_cv2(video_path):
    """Gets the total number of frames in a video using local OpenCV."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Could not open video locally: {video_path}")
        return None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return total_frames


def run_transnet_inference_local(video_path, transnet_script_path, model_dir, working_directory="."):
    """
    Runs TransNetV2 inference locally to get shot boundaries.
    Returns the path to the '.scenes.txt' file.
    """
    logger.info(f"Running LOCAL TransNetV2 inference on: {video_path}")
    video_filename = os.path.basename(video_path)
    base_name = os.path.splitext(video_filename)[0]
    scenes_file_path = os.path.join(working_directory, f"{base_name}.scenes.txt")

    # Pre-cleanup of potential old files in working directory
    for ext in [".scenes.txt", ".predictions.txt", ".vis.png"]:
        old_file = os.path.join(working_directory, base_name + ext)
        if os.path.exists(old_file):
            try:
                os.remove(old_file)
                logger.debug(f"Pre-emptively removed old file from working directory: {old_file}")
            except OSError as e:
                logger.warning(f"Could not pre-emptively remove old file {old_file}: {e}")
        # Also check if TransNetV2 writes next to the video file
        old_file_orig_loc = video_path + ext
        if os.path.exists(old_file_orig_loc):
            try:
                os.remove(old_file_orig_loc)
                logger.debug(f"Pre-emptively removed old file from original video location: {old_file_orig_loc}")
            except OSError as e:
                logger.warning(f"Could not pre-emptively remove old file {old_file_orig_loc}: {e}")

    python_executable = sys.executable
    command = [
        python_executable, transnet_script_path,
        video_path,
        "--weights", model_dir
    ]
    logger.debug(f"Local TransNetV2 command: {' '.join(command)}")

    process = None
    try:
        # TransNetV2's transnetv2.py script typically writes output files
        # in the same directory as the input video.
        # We will run it with cwd=working_directory and then move the output.
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=working_directory)
        stdout_bytes, stderr_bytes = process.communicate(timeout=3600)

        process_stdout = stdout_bytes.decode(errors='ignore')
        process_stderr = stderr_bytes.decode(errors='ignore')

        if process.returncode != 0:
            logger.error(f"Local TransNetV2 inference failed for {video_filename} (Return Code: {process.returncode}):")
            if process_stdout.strip(): logger.error(f"STDOUT: {process_stdout.strip()}")
            if process_stderr.strip(): logger.error(f"STDERR: {process_stderr.strip()}")
            return None

        logger.info(f"Local TransNetV2 inference successful for {video_filename}.")
        if process_stdout.strip(): logger.debug(f"Local TransNetV2 STDOUT:\n{process_stdout.strip()}")
        if process_stderr.strip(): logger.warning(f"Local TransNetV2 STDERR:\n{process_stderr.strip()}")

        # Check if scenes file was created next to the video, then move it
        expected_scenes_file_orig_loc = video_path + ".scenes.txt"
        if os.path.exists(expected_scenes_file_orig_loc):
            try:
                shutil.move(expected_scenes_file_orig_loc, scenes_file_path)
                logger.info(f"Moved scenes file from video directory to working directory: {scenes_file_path}")
                # Clean up other potential files if they were moved along
                for ext_other in [".predictions.txt", ".vis.png"]:
                    orig_other_file = video_path + ext_other
                    if os.path.exists(orig_other_file):
                        try:
                            # Move to working dir or just delete if not needed
                            target_other_file = os.path.join(working_directory, base_name + ext_other)
                            shutil.move(orig_other_file, target_other_file)
                            logger.info(f"Moved associated file {orig_other_file} to {target_other_file}")
                        except Exception as e_mv_other:
                            logger.warning(f"Could not move {orig_other_file}: {e_mv_other}")
                return scenes_file_path
            except Exception as e_move:
                logger.error(
                    f"Failed to move scenes file {expected_scenes_file_orig_loc} to {scenes_file_path}: {e_move}")
                return None
        elif os.path.exists(scenes_file_path):  # Check if it was somehow written to cwd directly
            logger.info(f"Scenes file found directly in working directory: {scenes_file_path}")
            return scenes_file_path
        else:
            logger.error(
                f"Scenes file not found at {expected_scenes_file_orig_loc} or {scenes_file_path} after local inference.")
            return None

    except subprocess.TimeoutExpired:
        logger.error(f"Local TransNetV2 inference timed out for {video_filename}.")
        if process: process.kill()
        return None
    except Exception as e:
        logger.error(f"Exception during local TransNetV2 inference for {video_filename}: {e}", exc_info=True)
        return None


def run_transnet_inference_nuclio_upload(video_path, nuclio_url, working_directory):
    """
    Uploads a video file to a Nuclio endpoint for TransNetV2 inference.
    Receives scene data and writes it to a '.scenes.txt' file.
    Returns the path to the '.scenes.txt' file and total frames from Nuclio.
    """
    original_video_filename = os.path.basename(video_path)
    base_name = os.path.splitext(original_video_filename)[0]
    scenes_file_path = os.path.join(working_directory, f"{base_name}.scenes.txt")

    logger.info(f"Uploading video '{original_video_filename}' to Nuclio ({nuclio_url}) for inference.")

    try:
        with open(video_path, 'rb') as f_video:
            # Use a generic filename for the request part to avoid issues with special characters
            generic_filename_for_request = "video.mp4"
            dummy_data = {'info': 'flexible_inference_upload'}

            logger.debug(
                f"Uploading (original: '{original_video_filename}') with part filename '{generic_filename_for_request}'. "
                f"Adding dummy data: {dummy_data}")

            files = {'video_file': (generic_filename_for_request, f_video)}
            response = requests.post(nuclio_url, files=files, data=dummy_data, timeout=3600)  # 1 hour timeout

        response.raise_for_status()  # Raise HTTPError for bad responses (4XX or 5XX)

        result = response.json()
        scenes_data = result.get('scenes')
        total_frames_nuclio = result.get('total_frames_in_video')
        server_reported_filename = result.get('original_filename')

        if server_reported_filename:
            logger.info(f"Nuclio server processed file under the name: '{server_reported_filename}'")

        if scenes_data is None:  # Check if 'scenes' key exists and is not None
            logger.error(
                f"Nuclio response for {original_video_filename} did not contain valid 'scenes' data. Response: {result}")
            return None, None

        with open(scenes_file_path, 'w', encoding='utf-8') as f_scenes:
            for start_frame, end_frame in scenes_data:
                f_scenes.write(f"{start_frame} {end_frame}\n")

        logger.info(
            f"Successfully received and wrote scenes from Nuclio for {original_video_filename} to {scenes_file_path}")
        return scenes_file_path, total_frames_nuclio

    except requests.exceptions.Timeout:
        logger.error(f"Nuclio request timed out for {original_video_filename}.")
        return None, None
    except requests.exceptions.RequestException as e:
        logger.error(f"Nuclio request failed for {original_video_filename}: {e}")
        if hasattr(e, 'response') and e.response is not None:
            logger.error(f"Nuclio response content: {e.response.text}")
        return None, None
    except json.JSONDecodeError:
        logger.error(
            f"Failed to decode JSON response from Nuclio for {original_video_filename}. "
            f"Response: {response.text if 'response' in locals() and hasattr(response, 'text') else 'No response object or text'}")
        return None, None
    except FileNotFoundError:
        logger.error(f"Video file not found locally for upload: {video_path}")
        return None, None
    except Exception as e:
        logger.error(f"An unexpected error occurred during Nuclio inference for {original_video_filename}: {e}",
                     exc_info=True)
        return None, None


def parse_scenes_file(scenes_file_path, total_frames_from_source):
    """
    Parses the .scenes.txt file.
    Uses total_frames_from_source (either local cv2 or Nuclio's report) for clamping.
    """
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

                    if total_frames_from_source is not None and total_frames_from_source > 0:
                        if end_frame >= total_frames_from_source:
                            logger.warning(
                                f"End_frame {end_frame} from scenes file is >= total_frames {total_frames_from_source} in {scenes_file_path} line {line_number}. Clamping to {total_frames_from_source - 1}.")
                            end_frame = total_frames_from_source - 1
                    elif total_frames_from_source == 0:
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

    if not shots and total_frames_from_source is not None and total_frames_from_source > 0:
        logger.info(
            f"No valid shots from scenes file: {scenes_file_path}. Assuming single shot for the entire video.")
        shots.append((0, total_frames_from_source - 1))
    elif shots:
        shots.sort(key=lambda x: x[0])
    return shots


# --- Main Execution Block ---
if __name__ == "__main__":
    overall_start_time = time.perf_counter()

    parser = argparse.ArgumentParser(
        description="Detects video transitions using local or server-based TransNetV2 inference "
                    "and categorizes original videos. No cutting is performed."
    )
    parser.add_argument("input_source", help="Path to a directory containing video files to process.")
    parser.add_argument("--output_dir", default="./r_categorized_videos",
                        help="Base directory to store categorized videos.")
    parser.add_argument("--log_file", default="video_detection_flexible_log.txt",
                        help="Path to the log file.")
    parser.add_argument("--inference_mode", choices=['local', 'server'], default='local',
                        help="Choose inference mode: 'local' or 'server'. Default: 'local'.")
    # Server-specific arguments
    parser.add_argument("--nuclio_url", default="http://192.168.10.158:32780/",  # Example default
                        help="URL of the TransNetV2 Nuclio function endpoint (required if inference_mode is 'server').")
    # Local-specific arguments
    parser.add_argument("--transnet_script_local", default="inference/transnetv2.py",  # Example default
                        help="Path to the local transnetv2.py script (required if inference_mode is 'local').")
    parser.add_argument("--model_dir_local", default="inference/transnetv2-weights",  # Example default
                        help="Path to the local TransNetV2 model directory (required if inference_mode is 'local').")

    args = parser.parse_args()

    # --- Log File Setup ---
    log_file_path = args.log_file
    log_dir = os.path.dirname(log_file_path)
    if log_dir and not os.path.exists(log_dir):
        try:
            os.makedirs(log_dir, exist_ok=True)
        except OSError as e:
            if not os.path.isdir(log_dir): logger.error(f"Failed to create log directory {log_dir}: {e}")

    # Remove existing file handlers to prevent duplicate logging if script is re-run in same session
    for handler_instance in logger.handlers[:]:
        if isinstance(handler_instance, logging.FileHandler):
            logger.removeHandler(handler_instance)
            handler_instance.close()
    try:
        file_handler = logging.FileHandler(log_file_path, encoding='utf-8', mode='a')  # Append mode
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                                      datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        logger.error(f"Failed to set up file logging to {log_file_path}: {e}. Logging to console only.")

    logger.info(f"Flexible Video Transition Detection Script Started (Mode: {args.inference_mode}).")
    logger.info(f"Arguments: {args}")

    # --- Validate mode-specific arguments ---
    if args.inference_mode == 'server' and not args.nuclio_url:
        logger.error("Nuclio URL (--nuclio_url) is required for 'server' inference mode.")
        sys.exit(1)
    if args.inference_mode == 'local':
        if not os.path.exists(args.transnet_script_local):
            logger.error(f"Local TransNet script not found: {args.transnet_script_local} (required for 'local' mode).")
            sys.exit(1)
        if not os.path.exists(args.model_dir_local):
            logger.error(f"Local model directory not found: {args.model_dir_local} (required for 'local' mode).")
            sys.exit(1)

    # --- Timings Dictionary ---
    timings = {
        "total_script_time": 0, "find_video_files_time": 0, "videos_processed": 0,
        "videos_with_transitions": 0, "videos_without_transitions": 0,
        "per_video_processing_times": [], "get_total_frames_local_cv2_times": [],
        "run_transnet_inference_times": [], "parse_scenes_file_times": [],
    }

    # --- Directory Setup ---
    if not os.path.exists(args.input_source):
        logger.error(f"Input source directory does not exist: {args.input_source}")
        sys.exit(1)
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        logger.info(f"Created base output directory: {args.output_dir}")

    dir_with_transitions = os.path.join(args.output_dir, "videos_with_transitions")
    dir_without_transitions = os.path.join(args.output_dir, "videos_without_transitions")
    os.makedirs(dir_with_transitions, exist_ok=True)
    os.makedirs(dir_without_transitions, exist_ok=True)

    # --- Find Video Files ---
    find_files_start_time = time.perf_counter()
    video_files = find_video_files(args.input_source, output_dir_to_skip=args.output_dir)
    timings["find_video_files_time"] = time.perf_counter() - find_files_start_time
    logger.info(f"Time for find_video_files: {timings['find_video_files_time']:.2f}s.")

    if not video_files:
        logger.warning("No video files found to process.")
    else:
        logger.info(f"Processing {len(video_files)} video(s) using {args.inference_mode} mode.")

    # --- Main Processing Loop ---
    for video_path in tqdm(video_files, desc="Processing videos", unit="video"):
        video_processing_start_time = time.perf_counter()
        video_original_filename = os.path.basename(video_path)
        video_basename_stem = Path(video_path).stem

        # Temporary directory for this video's scene file
        # Placed inside the main output_dir to keep things tidy if script aborts
        video_temp_work_dir = os.path.join(args.output_dir, f"{video_basename_stem}_temp_work")
        os.makedirs(video_temp_work_dir, exist_ok=True)

        try:
            logger.info(f"--- Starting processing for video: {video_path} ---")

            # Get local frames (useful for parsing if server doesn't provide or as a fallback)
            get_frames_local_start_time = time.perf_counter()
            total_frames_from_local_cv2 = get_total_frames_local_cv2(video_path)
            get_frames_local_time = time.perf_counter() - get_frames_local_start_time
            timings["get_total_frames_local_cv2_times"].append(get_frames_local_time)
            logger.info(
                f"Time for get_total_frames (local cv2) for {video_basename_stem}: {get_frames_local_time:.2f}s.")

            if total_frames_from_local_cv2 is None or total_frames_from_local_cv2 <= 0:
                logger.error(
                    f"Cannot process {video_path}: no frames ({total_frames_from_local_cv2}) or unreadable locally. Skipping.")
                continue  # Skip to next video

            logger.info(f"Total frames (local cv2) in {video_original_filename}: {total_frames_from_local_cv2}")

            scenes_file = None
            total_frames_from_inference = None  # Frames reported by inference source
            inference_start_time = time.perf_counter()

            if args.inference_mode == 'local':
                scenes_file = run_transnet_inference_local(
                    video_path, args.transnet_script_local, args.model_dir_local, video_temp_work_dir
                )
                # Local inference doesn't typically return total_frames, rely on local cv2
                total_frames_from_inference = total_frames_from_local_cv2
            elif args.inference_mode == 'server':
                scenes_file, total_frames_from_inference = run_transnet_inference_nuclio_upload(
                    video_path, args.nuclio_url, video_temp_work_dir
                )

            inference_time = time.perf_counter() - inference_start_time
            timings["run_transnet_inference_times"].append(inference_time)
            logger.info(
                f"Time for TransNet inference ({args.inference_mode}) for {video_basename_stem}: {inference_time:.2f}s.")

            if total_frames_from_inference is not None and args.inference_mode == 'server':
                logger.info(
                    f"Total frames reported by {args.inference_mode} inference for {video_basename_stem}: {total_frames_from_inference}")
                frames_for_parsing = total_frames_from_inference
            else:
                if args.inference_mode == 'server':
                    logger.warning(
                        f"Server inference did not report total_frames. Using locally determined frames ({total_frames_from_local_cv2}) for scene parsing.")
                frames_for_parsing = total_frames_from_local_cv2

            if scenes_file is None:
                logger.error(
                    f"Failed to get scenes file from {args.inference_mode} inference for {video_path}. Skipping.")
                continue

            # Parse scenes
            parse_scenes_start_time = time.perf_counter()
            shots = parse_scenes_file(scenes_file, frames_for_parsing)
            parse_scenes_time = time.perf_counter() - parse_scenes_start_time
            timings["parse_scenes_file_times"].append(parse_scenes_time)
            logger.info(f"Time for parse_scenes_file for {video_basename_stem}: {parse_scenes_time:.2f}s.")
            logger.info(
                f"Detected {len(shots)} shot(s) for {video_original_filename} (based on {args.inference_mode} scenes): {shots if shots else 'None (or single scene assumed)'}")

            # Categorize and copy
            destination_path = ""
            if len(shots) > 1:
                logger.info(
                    f"Video '{video_original_filename}' has {len(shots)} detected shots. Categorized as 'With Transitions'.")
                timings["videos_with_transitions"] += 1
                destination_path = os.path.join(dir_with_transitions, video_original_filename)
            else:  # len(shots) <= 1
                logger.info(
                    f"Video '{video_original_filename}' has {len(shots)} detected shot(s). Categorized as 'Without Transitions'.")
                timings["videos_without_transitions"] += 1
                destination_path = os.path.join(dir_without_transitions, video_original_filename)

            try:
                if os.path.exists(destination_path):
                    # To avoid issues with overwriting identical files from different source paths
                    # if the input_source has duplicates that map to the same output filename.
                    # A more robust solution might involve unique naming if overwriting is not desired.
                    logger.warning(f"Destination file {destination_path} already exists. Overwriting.")
                shutil.copy2(video_path, destination_path)  # copy2 preserves metadata
                logger.info(f"Copied '{video_original_filename}' to '{destination_path}'")
            except Exception as e_copy:
                logger.error(f"Failed to copy '{video_original_filename}' to '{destination_path}': {e_copy}")

        except Exception as e:
            logger.error(f"Unexpected error processing {video_path}: {e}", exc_info=True)
        finally:
            # Clean up temporary working directory for this video
            if os.path.exists(video_temp_work_dir):
                try:
                    shutil.rmtree(video_temp_work_dir)
                    logger.debug(f"Cleaned up temporary working directory: {video_temp_work_dir}")
                except Exception as e_rm_temp:
                    logger.error(f"Error removing temporary working directory {video_temp_work_dir}: {e_rm_temp}")

            video_processing_time = time.perf_counter() - video_processing_start_time
            timings["per_video_processing_times"].append(video_processing_time)
            logger.info(f"--- Finished processing for video: {video_path}. Time: {video_processing_time:.2f}s ---")
            timings["videos_processed"] += 1

    # --- Benchmark Summary ---
    overall_end_time = time.perf_counter()
    timings["total_script_time"] = overall_end_time - overall_start_time

    logger.info(f"--- BENCHMARK SUMMARY (Inference Mode: {args.inference_mode}) ---")
    logger.info(f"Total script execution time: {timings['total_script_time']:.2f} seconds.")
    logger.info(f"Time for finding video files: {timings['find_video_files_time']:.2f} seconds.")
    logger.info(f"Number of videos processed: {timings['videos_processed']}")
    logger.info(f"Videos with detected transitions: {timings['videos_with_transitions']}")
    logger.info(f"Videos without detected transitions: {timings['videos_without_transitions']}")

    if timings["get_total_frames_local_cv2_times"] and timings["videos_processed"] > 0:
        avg_get_frames = sum(timings["get_total_frames_local_cv2_times"]) / len(
            timings["get_total_frames_local_cv2_times"])
        logger.info(f"Average time for get_total_frames (local cv2) per video: {avg_get_frames:.2f} seconds.")
    if timings["run_transnet_inference_times"] and timings["videos_processed"] > 0:
        avg_transnet = sum(timings["run_transnet_inference_times"]) / len(timings["run_transnet_inference_times"])
        logger.info(
            f"Average time for TransNet inference ({args.inference_mode}) per video: {avg_transnet:.2f} seconds.")
    if timings["parse_scenes_file_times"] and timings["videos_processed"] > 0:
        avg_parse_scenes = sum(timings["parse_scenes_file_times"]) / len(timings["parse_scenes_file_times"])
        logger.info(f"Average time for parse_scenes_file per video: {avg_parse_scenes:.2f} seconds.")
    if timings["per_video_processing_times"] and timings["videos_processed"] > 0:
        avg_per_video = sum(timings["per_video_processing_times"]) / timings["videos_processed"]
        logger.info(
            f"Average total processing time per video (detection & categorization): {avg_per_video:.2f} seconds.")
    logger.info("All processing complete. Videos categorized and original files copied.")
