# -*- coding: utf-8 -*-
"""
Time:     2025/6/7 11:00  # 修改为实际时间
Author:   ZhaoQi Cao(Clara)
Version:  V 1.3 # 版本更新: 增加推理前清理旧输出文件的逻辑
File:     test_and_cut_video.py
date:     2025/6/7 # 修改为实际日期
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import os
import subprocess
import argparse
import cv2  # For getting total frames
import logging
from pathlib import Path  # 用于更方便地处理路径
from tqdm import tqdm  # 用于进度条
import shutil  # 用于移动文件

# --- 配置日志 ---
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger(__name__)

# 支持的视频文件扩展名
SUPPORTED_VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']


def find_video_files(input_dir):
    """
    Recursively finds all video files in the given directory.
    """
    video_files = []
    logger.info(f"Searching for video files in: {input_dir}")
    for root, _, files in os.walk(input_dir):
        for file in files:
            if any(file.lower().endswith(ext) for ext in SUPPORTED_VIDEO_EXTENSIONS):
                video_files.append(os.path.join(root, file))
    logger.info(f"Found {len(video_files)} video file(s).")
    return video_files

# In test_and_cut_video.py

# ... (other parts of the script remain the same) ...

def run_transnet_inference(video_path, transnet_script_path, model_dir, working_directory="."):
    """
    Runs TransNetV2 inference to get shot boundaries.
    Returns the path to the '.scenes.txt' file located in the working_directory.
    """
    logger.info(f"Running TransNetV2 inference on: {video_path}")
    video_filename = os.path.basename(video_path) # e.g., "myvideo.mp4"
    base_name = os.path.splitext(video_filename)[0] # e.g., "myvideo" (for target filename in working_dir)
    original_video_dir = os.path.dirname(video_path)

    # --- Pre-cleanup: 尝试删除原始视频目录中与该视频相关的旧输出文件 ---
    # This should target the names transnetv2.py actually creates
    files_to_pre_cleanup = [
        video_path + ".scenes.txt",       # CHANGED: Was f"{base_name}.scenes.txt"
        video_path + ".predictions.txt",  # CHANGED: Was f"{base_name}.predictions.txt"
        video_path + ".vis.png"           # CHANGED: Was f"{base_name}.vis.png"
    ]
    for old_file_path in files_to_pre_cleanup:
        if os.path.exists(old_file_path):
            try:
                os.remove(old_file_path)
                logger.info(f"Pre-emptively removed old file: {old_file_path}")
            except OSError as e:
                logger.warning(f"Could not pre-emptively remove old file {old_file_path}: {e}")
    # --- 预清理结束 ---

    command = [
        "python", transnet_script_path,
        video_path,
        "--weights", model_dir
    ]

    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=working_directory)
        stdout_bytes, stderr_bytes = process.communicate(timeout=3600)

        process_stdout = stdout_bytes.decode(errors='ignore')
        process_stderr = stderr_bytes.decode(errors='ignore')

        if process.returncode != 0:
            logger.error(f"TransNetV2 inference failed for {video_filename}:")
            logger.error(f"STDOUT: {process_stdout}")
            logger.error(f"STDERR: {process_stderr}")
            return None

        logger.info(f"TransNetV2 inference successful for {video_filename} (exit code 0).")
        if process_stdout.strip():
            logger.info(f"TransNetV2 STDOUT for {video_filename}:\n{process_stdout.strip()}")
        if process_stderr.strip():
            logger.warning(
                f"TransNetV2 STDERR for {video_filename} (though exit code was 0):\n{process_stderr.strip()}")

    except subprocess.TimeoutExpired:
        logger.error(f"TransNetV2 inference timed out for {video_filename}.")
        if process:
            process.kill()
            try:
                stdout_bytes, stderr_bytes = process.communicate(timeout=5)
                process_stdout = stdout_bytes.decode(errors='ignore')
                process_stderr = stderr_bytes.decode(errors='ignore')
                if process_stdout.strip():
                    logger.error(f"STDOUT (on timeout): {process_stdout.strip()}")
                if process_stderr.strip():
                    logger.error(f"STDERR (on timeout): {process_stderr.strip()}")
            except Exception as e_comm:
                logger.error(f"Error getting output after timeout kill: {e_comm}")
        return None
    except Exception as e:
        logger.error(f"Exception during TransNetV2 inference for {video_filename}: {e}")
        return None

    # --- 文件查找和移动逻辑 ---
    # 目标路径：在 working_directory 中 (this uses base_name, which is correct for the final location)
    target_scenes_file_in_working_dir = os.path.join(working_directory, f"{base_name}.scenes.txt")
    target_predictions_file_in_working_dir = os.path.join(working_directory, f"{base_name}.predictions.txt")

    # 原始视频目录中的实际路径 (transnetv2.py 默认输出到这里, using full video_path + extension)
    # video_path already includes the full path to the video file, e.g., /path/to/myvideo.mp4
    expected_scenes_file_in_original_dir = video_path + ".scenes.txt" # CHANGED
    expected_predictions_file_in_original_dir = video_path + ".predictions.txt" # CHANGED

    scenes_file_found_path = None

    # 1. 首先检查 working_directory (如果 transnetv2.py 被修改为输出到 CWD, or if already moved)
    if os.path.exists(target_scenes_file_in_working_dir):
        logger.info(f"Found scenes file directly in working directory: {target_scenes_file_in_working_dir}")
        scenes_file_found_path = target_scenes_file_in_working_dir
    # 2. 如果不在 working_directory，检查原始视频目录 (transnetv2.py 的默认行为)
    elif os.path.exists(expected_scenes_file_in_original_dir):
        logger.info(f"Found scenes file in original video directory: {expected_scenes_file_in_original_dir}")
        try:
            # 移动 .scenes.txt 到 working_directory (this also renames it to base_name.scenes.txt)
            shutil.move(expected_scenes_file_in_original_dir, target_scenes_file_in_working_dir)
            logger.info(f"Moved scenes file to: {target_scenes_file_in_working_dir}")
            scenes_file_found_path = target_scenes_file_in_working_dir

            # 尝试移动 .predictions.txt (如果存在)
            if os.path.exists(expected_predictions_file_in_original_dir):
                shutil.move(expected_predictions_file_in_original_dir, target_predictions_file_in_working_dir)
                logger.info(f"Moved predictions file to: {target_predictions_file_in_working_dir}")
        except Exception as e:
            logger.error(
                f"Failed to move scenes/predictions file from '{expected_scenes_file_in_original_dir}' to '{target_scenes_file_in_working_dir}': {e}")
            return None
    else:
        logger.error(f"Scenes file not found in working directory ({target_scenes_file_in_working_dir}) "
                     f"nor in original video directory ({expected_scenes_file_in_original_dir}).") # Log the path it actually checked
        return None

    return scenes_file_found_path

# ... (rest of the test_and_cut_video.py script) ...


def get_total_frames(video_path):
    """Gets the total number of frames in a video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Could not open video: {video_path}")
        return None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return total_frames


def parse_scenes_file(scenes_file_path, total_frames):
    """
    Parses the .scenes.txt file.
    Returns a list of (start_frame, end_frame) tuples for each shot.
    """
    if not os.path.exists(scenes_file_path):
        logger.error(f"Scenes file not found for parsing: {scenes_file_path}")
        return []

    shots = []
    try:
        with open(scenes_file_path, 'r', encoding='utf-8') as f:
            raw_lines = f.readlines()
            transition_frames = []
            for line in raw_lines:
                stripped_line = line.strip()
                if stripped_line.isdigit():
                    transition_frames.append(int(stripped_line))
                elif stripped_line:
                    logger.warning(f"Non-digit line found in scenes file '{scenes_file_path}': '{stripped_line}'")
    except Exception as e:
        logger.error(f"Error reading or parsing scenes file {scenes_file_path}: {e}")
        return []

    if not transition_frames:
        logger.warning(
            f"No valid transition frames found in scenes file: {scenes_file_path}. Assuming single shot for video.")
        if total_frames > 0:
            shots.append((0, total_frames - 1))
        else:
            logger.error(f"Total frames is {total_frames}, cannot create a single shot.")
        return shots

    transition_frames.sort()

    if not transition_frames or transition_frames[0] != 0:
        transition_frames.insert(0, 0)

    unique_transition_frames = []
    if transition_frames:
        unique_transition_frames.append(transition_frames[0])
        for frame in transition_frames[1:]:
            if frame > unique_transition_frames[-1]:
                unique_transition_frames.append(frame)
    transition_frames = unique_transition_frames

    for i in range(len(transition_frames)):
        start_frame = transition_frames[i]
        if start_frame >= total_frames and total_frames > 0:
            logger.warning(
                f"Start frame {start_frame} is beyond total frames {total_frames - 1}. Skipping remaining shots.")
            break
        if total_frames == 0 and start_frame > 0:
            logger.warning(f"Start frame {start_frame} for a video with 0 total frames. Skipping.")
            break

        if i + 1 < len(transition_frames):
            end_frame = transition_frames[i + 1] - 1
        else:
            end_frame = total_frames - 1

        if end_frame >= total_frames and total_frames > 0:
            end_frame = total_frames - 1

        if end_frame >= start_frame and total_frames > 0:
            shots.append((start_frame, end_frame))
        elif total_frames > 0:
            logger.warning(
                f"Invalid shot detected or video has 0 frames: start_frame {start_frame}, end_frame {end_frame} (total_frames: {total_frames}). Skipping.")

    if shots:
        logger.info(
            f"Detected {len(shots)} shots for {os.path.basename(scenes_file_path)} (start_frame, end_frame_inclusive): {shots}")
    else:
        logger.warning(f"No shots were derived from {os.path.basename(scenes_file_path)}.")
    return shots


def cut_video_into_shots(video_path, shots, video_output_dir):
    """
    Cuts the video into shots using ffmpeg based on frame numbers.
    Saves shots into the video_specific output directory.
    """
    video_basename = Path(video_path).stem
    logger.info(f"Starting to cut {len(shots)} shots for video: {video_basename}")
    for i, (start_frame, end_frame) in enumerate(tqdm(shots, desc=f"Cutting shots for {video_basename}", unit="shot")):
        start_frame = int(start_frame)
        end_frame = int(end_frame)

        output_shot_filename = f"{video_basename}_shot_{i + 1:03d}.mp4"
        output_shot_path = os.path.join(video_output_dir, output_shot_filename)

        logger.debug(f"Preparing to cut shot {i + 1}: frames {start_frame}-{end_frame} -> {output_shot_path}")

        ffmpeg_command = [
            "ffmpeg",
            "-loglevel", "error", # 只记录 ffmpeg 的错误信息
            "-i", video_path,
            "-vf", f"select='between(n,{start_frame},{end_frame})',setpts=PTS-STARTPTS",
            "-af", f"aselect='between(n,{start_frame},{end_frame})',asetpts=PTS-STARTPTS", # 应用于音频流
            "-c:v", "libx264",      # 视频编码器
            "-preset", "ultrafast", # 编码速度预设
            "-crf", "23",           # 视频质量 (Constant Rate Factor)
            "-c:a", "aac",          # 音频编码器
            "-y",                   # 覆盖输出文件而不询问
            output_shot_path
        ]

        try:
            process = subprocess.Popen(ffmpeg_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout, stderr = process.communicate(timeout=300) # ffmpeg 切割超时设置为5分钟

            if process.returncode != 0:
                logger.error(f"ffmpeg failed for shot {output_shot_filename}:")
                logger.error(f"FFMPEG STDERR: {stderr.decode(errors='ignore').strip()}")
                logger.error(f"FFMPEG STDOUT: {stdout.decode(errors='ignore').strip()}")
            else:
                logger.info(f"Successfully created {output_shot_filename}")
        except subprocess.TimeoutExpired:
            logger.error(f"ffmpeg timed out for shot {output_shot_filename}.")
            if process:
                process.kill()
                stdout, stderr = process.communicate()
                logger.error(f"FFMPEG STDERR (on timeout): {stderr.decode(errors='ignore').strip()}")
                logger.error(f"FFMPEG STDOUT (on timeout): {stdout.decode(errors='ignore').strip()}")
        except Exception as e:
            logger.error(f"Exception during ffmpeg execution for shot {output_shot_filename}: {e}")


def process_single_video(video_path, args, base_output_dir):
    """
    Processes a single video: inference, parsing, and cutting.
    """
    logger.info(f"--- Starting processing for video: {video_path} ---")
    video_filename_stem = Path(video_path).stem

    current_video_processing_dir = os.path.join(base_output_dir, video_filename_stem)
    if not os.path.exists(current_video_processing_dir):
        os.makedirs(current_video_processing_dir)
        logger.info(f"Created processing/output directory for this video: {current_video_processing_dir}")

    total_frames = get_total_frames(video_path)
    if total_frames is None or total_frames == 0:
        logger.error(f"Cannot process video {video_path} as it has no frames or could not be read.")
        return
    logger.info(f"Total frames in {Path(video_path).name}: {total_frames}")

    scenes_file_path = run_transnet_inference(video_path, args.transnet_script, args.model_dir,
                                              working_directory=current_video_processing_dir)
    if not scenes_file_path:
        logger.error(f"Failed to get scenes file for {video_path}. Skipping this video.")
        return

    shots = parse_scenes_file(scenes_file_path, total_frames)
    if not shots:
        logger.error(f"No shots detected or parsed for {video_path}. Skipping cutting.")
        return

    cut_video_into_shots(video_path, shots, current_video_processing_dir)

    # 清理中间文件
    if scenes_file_path and os.path.exists(scenes_file_path):
        try:
            os.remove(scenes_file_path)
            logger.info(f"Removed intermediate file: {scenes_file_path}")
        except OSError as e:
            logger.error(f"Error removing file {scenes_file_path}: {e}")

    predictions_file_in_working_dir = os.path.join(current_video_processing_dir,
                                                   f"{video_filename_stem}.predictions.txt")
    if os.path.exists(predictions_file_in_working_dir):
        try:
            os.remove(predictions_file_in_working_dir)
            logger.info(f"Removed intermediate file: {predictions_file_in_working_dir}")
        except OSError as e:
            logger.error(f"Error removing file {predictions_file_in_working_dir}: {e}")

    logger.info(f"--- Finished processing for video: {video_path} ---")


def main():
    parser = argparse.ArgumentParser(
        description="Recursively find videos, run TransNetV2 inference, and cut into shots.")
    parser.add_argument("input_source", type=str,
                        help="Path to the input video file or a directory containing video files.")
    parser.add_argument("--transnet_script", type=str,
                        default="inference/transnetv2.py", # 假设 transnetv2.py 在 inference 子目录
                        help="Path to the TransNetV2 inference script.")
    parser.add_argument("--model_dir", type=str,
                        default="inference/transnetv2-weights", # 假设模型权重也在 inference 子目录
                        help="Path to the TransNetV2 pre-trained model directory.")
    parser.add_argument("--output_dir", type=str,
                        default="output_video_shots",
                        help="Base directory to save the cut video shots (subdirectories will be created for each video).")
    parser.add_argument("--log_file", type=str,
                        default="processing_log.txt",
                        help="Path to save the log file.")

    args = parser.parse_args()

    # --- 配置日志文件输出 ---
    # 确保日志文件处理器只添加一次
    root_logger = logging.getLogger()
    if not any(isinstance(handler, logging.FileHandler) and
               getattr(handler, 'baseFilename', None) == os.path.abspath(args.log_file) for handler in root_logger.handlers):
        file_handler = logging.FileHandler(args.log_file, mode='a', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                                      datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    logger.info("Script started.")
    logger.info(f"Arguments: {args}")

    if not os.path.exists(args.transnet_script):
        logger.critical(f"TransNetV2 script not found: {args.transnet_script}")
        return

    if not os.path.exists(args.model_dir):
        logger.critical(f"TransNetV2 model directory not found: {args.model_dir}")
        return

    video_files_to_process = []
    if os.path.isfile(args.input_source):
        if any(args.input_source.lower().endswith(ext) for ext in SUPPORTED_VIDEO_EXTENSIONS):
            video_files_to_process.append(args.input_source)
        else:
            logger.error(f"Input file {args.input_source} is not a supported video type.")
    elif os.path.isdir(args.input_source):
        video_files_to_process = find_video_files(args.input_source)
    else:
        logger.error(f"Input source not found: {args.input_source}")
        return

    if not video_files_to_process:
        logger.warning("No video files found to process.")
        return

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        logger.info(f"Created base output directory: {args.output_dir}")

    logger.info(f"Processing {len(video_files_to_process)} video(s)...")
    for video_path in tqdm(video_files_to_process, desc="Overall Video Processing Progress", unit="video"):
        try:
            process_single_video(video_path, args, args.output_dir)
        except Exception as e:
            logger.error(f"Unhandled exception during processing of video {video_path}: {e}", exc_info=True)

    logger.info("All processing complete.")


if __name__ == "__main__":
    main()