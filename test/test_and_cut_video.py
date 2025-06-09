# -*- coding: utf-8 -*-
"""
Time:     2025/6/7 19:00  # 修改为实际时间
Author:   ZhaoQi Cao(Clara)
Version:  V 1.4 # 版本更新: 修正 parse_scenes_file 函数以正确解析场景文件格式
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


def find_video_files(input_dir, output_dir_to_skip=None):  # 增加一个可选参数
    """
    Recursively finds all video files in the given directory,
    optionally skipping a specified output directory.
    """
    video_files = []
    logger.info(f"Searching for video files in: {input_dir}")
    # 规范化 output_dir_to_skip 以进行可靠的路径比较
    normalized_output_skip_path = None
    if output_dir_to_skip:
        normalized_output_skip_path = os.path.normpath(os.path.abspath(output_dir_to_skip))

    for root, dirs, files in os.walk(input_dir):
        current_root_abs = os.path.normpath(os.path.abspath(root))

        # 如果当前遍历的目录是输出目录或其子目录，则跳过
        if normalized_output_skip_path and current_root_abs.startswith(normalized_output_skip_path):
            logger.info(f"Skipping scan of output directory: {root}")
            dirs[:] = []  # 清空 dirs 列表，阻止 os.walk 进入此目录的子目录
            continue

        for file in files:
            # 过滤掉 macOS 的 ._* 文件和其他以点开头的隐藏文件
            if file.startswith('.'):
                continue
            if any(file.lower().endswith(ext) for ext in SUPPORTED_VIDEO_EXTENSIONS):
                video_files.append(os.path.join(root, file))
    logger.info(f"Found {len(video_files)} video file(s).")
    return video_files


def run_transnet_inference(video_path, transnet_script_path, model_dir, working_directory="."):
    """
    Runs TransNetV2 inference to get shot boundaries.
    Returns the path to the '.scenes.txt' file located in the working_directory.
    """
    logger.info(f"Running TransNetV2 inference on: {video_path}")
    video_filename = os.path.basename(video_path)  # e.g., "myvideo.mp4"
    base_name = os.path.splitext(video_filename)[0]  # e.g., "myvideo" (for target filename in working_dir)
    original_video_dir = os.path.dirname(video_path)

    # --- Pre-cleanup: 尝试删除原始视频目录中与该视频相关的旧输出文件 ---
    # This should target the names transnetv2.py actually creates
    files_to_pre_cleanup = [
        video_path + ".scenes.txt",
        video_path + ".predictions.txt",
        video_path + ".vis.png"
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
    target_scenes_file_in_working_dir = os.path.join(working_directory, f"{base_name}.scenes.txt")
    target_predictions_file_in_working_dir = os.path.join(working_directory, f"{base_name}.predictions.txt")

    expected_scenes_file_in_original_dir = video_path + ".scenes.txt"
    expected_predictions_file_in_original_dir = video_path + ".predictions.txt"

    scenes_file_found_path = None

    if os.path.exists(target_scenes_file_in_working_dir):
        logger.info(f"Found scenes file directly in working directory: {target_scenes_file_in_working_dir}")
        scenes_file_found_path = target_scenes_file_in_working_dir
    elif os.path.exists(expected_scenes_file_in_original_dir):
        logger.info(f"Found scenes file in original video directory: {expected_scenes_file_in_original_dir}")
        try:
            shutil.move(expected_scenes_file_in_original_dir, target_scenes_file_in_working_dir)
            logger.info(f"Moved scenes file to: {target_scenes_file_in_working_dir}")
            scenes_file_found_path = target_scenes_file_in_working_dir

            if os.path.exists(expected_predictions_file_in_original_dir):
                shutil.move(expected_predictions_file_in_original_dir, target_predictions_file_in_working_dir)
                logger.info(f"Moved predictions file to: {target_predictions_file_in_working_dir}")
        except Exception as e:
            logger.error(
                f"Failed to move scenes/predictions file from '{expected_scenes_file_in_original_dir}' to '{target_scenes_file_in_working_dir}': {e}")
            return None
    else:
        logger.error(f"Scenes file not found in working directory ({target_scenes_file_in_working_dir}) "
                     f"nor in original video directory ({expected_scenes_file_in_original_dir}).")
        return None

    return scenes_file_found_path


def get_total_frames(video_path):
    """Gets the total number of frames in a video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        # Log OpenCV error if available (requires newer OpenCV versions for good messages)
        # For older versions, this might not give much info.
        # cv_error = cv2.getErrorMsg() if hasattr(cv2, 'getErrorMsg') else "OpenCV error"
        # logger.error(f"Could not open video: {video_path}. OpenCV: {cv_error}")
        logger.error(f"Could not open video: {video_path}")
        return None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return total_frames


def parse_scenes_file(scenes_file_path, total_frames):
    """
    Parses the .scenes.txt file which contains start and end frames for each shot,
    one shot per line, space-separated.
    Returns a list of (start_frame, end_frame) tuples for each shot.
    """
    if not os.path.exists(scenes_file_path):
        logger.error(f"Scenes file not found for parsing: {scenes_file_path}")
        return []

    shots = []
    try:
        with open(scenes_file_path, 'r', encoding='utf-8') as f:
            for line_number, line in enumerate(f, 1):
                stripped_line = line.strip()
                if not stripped_line:  # Skip empty lines
                    continue

                parts = stripped_line.split()
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    start_frame = int(parts[0])
                    end_frame = int(parts[1])  # This is the end frame of the shot (inclusive)

                    # Validate frames against total_frames
                    if start_frame < 0:
                        logger.warning(
                            f"Invalid start_frame {start_frame} < 0 in {scenes_file_path} line {line_number}. Clamping to 0.")
                        start_frame = 0

                    # end_frame from TransNetV2 is inclusive and 0-indexed.
                    # If total_frames is N, valid frames are 0 to N-1.
                    if end_frame >= total_frames and total_frames > 0:
                        logger.warning(
                            f"End_frame {end_frame} from scenes file is >= total_frames {total_frames} in {scenes_file_path} line {line_number}. Clamping to {total_frames - 1}.")
                        end_frame = total_frames - 1
                    elif total_frames == 0 and end_frame > 0:
                        logger.warning(
                            f"Invalid end_frame {end_frame} for video with 0 total_frames in {scenes_file_path} line {line_number}. Skipping shot.")
                        continue
                    elif total_frames == 0 and end_frame == 0 and start_frame == 0:  # Special case for 0-frame video if it somehow yields a (0,0) shot
                        pass  # Allow (0,0) for a 0-frame video if that's a possible output

                    if start_frame > end_frame:
                        logger.warning(
                            f"Invalid shot (start_frame {start_frame} > end_frame {end_frame}) in {scenes_file_path} line {line_number}. Skipping shot.")
                        continue

                    shots.append((start_frame, end_frame))
                else:
                    # This warning will catch lines that are not two integers.
                    logger.warning(
                        f"Malformed line in scenes file '{scenes_file_path}' line {line_number}: '{stripped_line}'. Expected two integers separated by space.")

    except Exception as e:
        logger.error(f"Error reading or parsing scenes file {scenes_file_path}: {e}")
        return []

    if not shots:
        logger.warning(
            f"No valid shots derived from scenes file: {scenes_file_path}. Assuming single shot for the entire video.")
        if total_frames > 0:
            shots.append((0, total_frames - 1))
        # If total_frames is 0, shots will remain empty, which is correct.
    else:
        # Sort shots by start frame, just in case they are not ordered in the file
        shots.sort(key=lambda x: x[0])
        logger.info(
            f"Detected {len(shots)} shots for {os.path.basename(scenes_file_path)} (start_frame, end_frame_inclusive): {shots}")

    return shots


def cut_video_into_shots(video_path, shots, video_output_dir, padding_ms=500):
    """
    Cuts the video into shots using ffmpeg based on frame numbers.
    The start and end of each shot are REDUCED by padding_ms.
    (Note: The 'padding_ms' parameter is used here as a reduction amount).
    Saves shots into the video_specific output directory.
    """
    video_basename = Path(video_path).stem
    logger.info(f"Starting to cut {len(shots)} shots for video: {video_basename}, REDUCING each end by {padding_ms}ms.")

    # Get video properties (FPS and total frames) once
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Could not open video {video_path} for properties. Skipping cutting.")
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if not fps > 0:
        logger.error(f"Could not determine FPS for {video_path}. Skipping reduction cut.")
        return
    if video_total_frames == 0:
        logger.error(f"Video {video_path} has 0 frames. Skipping cutting.")
        return

    # Convert the reduction amount from milliseconds to frames
    reduction_frames = round(padding_ms / 1000 * fps)

    for i, (start_frame, end_frame) in enumerate(tqdm(shots, desc=f"Cutting shots for {video_basename}", unit="shot")):
        start_frame = int(start_frame)
        end_frame = int(end_frame)  # Inclusive end frame from parse_scenes_file

        # Calculate new target start and end frames after reduction
        target_start_frame = start_frame + reduction_frames
        target_end_frame = end_frame - reduction_frames  # This will also be an inclusive frame index

        # Check if the shot is too short for the reduction, making it invalid
        if target_end_frame < target_start_frame:
            logger.warning(
                f"Shot {i + 1} (original: {start_frame}-{end_frame}) is too short to apply {padding_ms}ms reduction "
                f"from both ends (would result in invalid segment: {target_start_frame}-{target_end_frame}). "
                f"Original duration: {(end_frame - start_frame + 1) / fps:.2f}s. Skipping this shot."
            )
            continue

        # Clamp the target frames to the video's actual boundaries
        # (0 to video_total_frames - 1)
        final_start_frame = max(0, target_start_frame)
        final_start_frame = min(final_start_frame, video_total_frames - 1)  # Ensure start isn't past video end

        final_end_frame = min(video_total_frames - 1, target_end_frame)
        final_end_frame = max(0, final_end_frame)  # Ensure end isn't before video start

        # Re-check validity after clamping.
        # This handles cases where clamping itself might make the segment invalid.
        if final_end_frame < final_start_frame:
            logger.warning(
                f"Shot {i + 1} (original: {start_frame}-{end_frame}) became invalid after reduction and clamping to video boundaries: "
                f"intended reduced ({target_start_frame}-{target_end_frame}), "
                f"clamped to ({final_start_frame}-{final_end_frame}). Skipping this shot."
            )
            continue

        output_shot_filename = f"{video_basename}_shot_{i + 1:03d}.mp4"
        output_shot_path = os.path.join(video_output_dir, output_shot_filename)

        logger.debug(
            f"Preparing to cut shot {i + 1}: original ({start_frame}-{end_frame}), "
            f"target reduced frames ({final_start_frame}-{final_end_frame}) -> {output_shot_path}")

        ffmpeg_command = [
            "ffmpeg",
            "-loglevel", "error",
            "-i", video_path,
            "-vf", f"select='between(n,{final_start_frame},{final_end_frame})',setpts=PTS-STARTPTS",
            "-af", f"aselect='between(n,{final_start_frame},{final_end_frame})',asetpts=PTS-STARTPTS",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "23",
            "-c:a", "aac",
            "-y",  # Overwrite output files without asking
            output_shot_path
        ]

        try:
            process = subprocess.Popen(ffmpeg_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout_bytes, stderr_bytes = process.communicate(timeout=300)

            stdout = stdout_bytes.decode(errors='ignore')
            stderr = stderr_bytes.decode(errors='ignore')

            if process.returncode != 0:
                logger.error(f"ffmpeg failed for shot {output_shot_filename}:")
                if stderr.strip(): logger.error(f"FFMPEG STDERR: {stderr.strip()}")
                if stdout.strip(): logger.error(f"FFMPEG STDOUT: {stdout.strip()}")
            else:
                logger.info(f"Successfully created {output_shot_filename}")

        except subprocess.TimeoutExpired:
            logger.error(f"ffmpeg timed out for shot {output_shot_filename}.")
            if process:
                process.kill()
                try:
                    stdout_bytes, stderr_bytes = process.communicate(timeout=5)
                    stdout = stdout_bytes.decode(errors='ignore')
                    stderr = stderr_bytes.decode(errors='ignore')
                    if stderr.strip(): logger.error(f"FFMPEG STDERR (on timeout kill): {stderr.strip()}")
                    if stdout.strip(): logger.error(f"FFMPEG STDOUT (on timeout kill): {stdout.strip()}")
                except Exception as e_comm_kill:
                    logger.error(f"Error getting output after ffmpeg timeout kill: {e_comm_kill}")
        except Exception as e:
            logger.error(f"Exception during ffmpeg processing for shot {output_shot_filename}: {e}")

    logger.info(f"Finished cutting {len(shots)} shots for video: {video_basename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process videos using TransNetV2 to detect shot boundaries and cut the videos into shots.")
    parser.add_argument("input_source", help="Path to a directory containing video files to process.")
    parser.add_argument("--transnet_script", required=False, default="inference/transnetv2.py",
                        help="Path to the transnetv2.py script.")
    parser.add_argument("--model_dir", required=False, default="inference/transnetv2-weights",
                        help="Path to the TransNetV2 model directory.")
    parser.add_argument("--output_dir", required=False, default="./r",
                        help="Base directory to output processed videos.  A subdirectory will be created for each video.")
    parser.add_argument("--log_file", required=False, default="my_processing_log.txt",
                        help="Path to the log file.")

    args = parser.parse_args()

    # --- 日志文件设置 ---
    log_file_path = args.log_file
    log_dir = os.path.dirname(log_file_path)  # 获取日志文件所在目录
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)  # 如果日志目录不存在，则创建它

    # 创建一个file handler，将日志写入文件
    file_handler = logging.FileHandler(log_file_path, encoding='utf-8')
    file_handler.setLevel(logging.INFO)  # 设置日志级别为INFO

    # 创建一个formatter并将其添加到handler
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                                  datefmt='%Y-%m-%d %H:%M:%S')
    file_handler.setFormatter(formatter)

    # 将handler添加到logger
    logger.addHandler(file_handler)

    logger.info("Script started.")
    logger.info(f"Arguments: {args}")

    input_source = args.input_source
    transnet_script = args.transnet_script
    model_dir = args.model_dir
    output_dir = args.output_dir

    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Created base output directory: {output_dir}")
    else:
        logger.info(f"Base output directory already exists: {output_dir}")

    video_files = find_video_files(input_source, output_dir_to_skip=output_dir)  # 排除 output_dir
    if not video_files:
        logger.warning("No video files found to process.")
        logger.info("All processing complete.")
        exit()

    logger.info(f"Processing {len(video_files)} video(s)...")

    for video_path in video_files:
        try:
            # --- 视频特定处理开始 ---
            video_basename = Path(video_path).stem
            logger.info(f"--- Starting processing for video: {video_path} ---")

            # 为当前视频创建处理目录和输出目录
            video_output_dir = os.path.join(output_dir, video_basename)
            if not os.path.exists(video_output_dir):
                os.makedirs(video_output_dir)
                logger.info(f"Created processing/output directory for this video: {video_output_dir}")
            else:
                logger.info(f"Processing/output directory already exists: {video_output_dir}")

            total_frames = get_total_frames(video_path)
            if total_frames is None or total_frames == 0:
                logger.error(
                    f"Cannot process video {video_path} as it has no frames or could not be read. Skipping.")
                continue  # Skip to the next video
            logger.info(f"Total frames in {os.path.basename(video_path)}: {total_frames}")

            # 运行 TransNetV2 推理
            scenes_file = run_transnet_inference(video_path, transnet_script, model_dir,
                                                 working_directory=video_output_dir)

            if scenes_file is None:
                logger.error(f"Failed to get scenes file for {video_path}. Skipping this video.")
                continue  # Skip to the next video

            # 解析场景文件
            shots = parse_scenes_file(scenes_file, total_frames)

            # 将视频剪切成镜头
            cut_video_into_shots(video_path, shots, video_output_dir, padding_ms=500)

        except Exception as e:
            logger.error(f"An unexpected error occurred while processing {video_path}: {e}")

    logger.info("All processing complete.")
