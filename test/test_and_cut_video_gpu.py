# -*- coding: utf-8 -*-
"""
Time:     2025/6/8 10:00  # 实际时间
Author:   ZhaoQi Cao(Clara) & Gemini Code Assist
Version:  V 1.6 # 版本更新: 增加耗时统计和 benchmark 支持
File:     test_and_cut_video_gpu.py
date:     2025/6/8 # 实际日期
Describe: Process videos using TransNetV2 and cut them with optional ffmpeg GPU acceleration.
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
from pathlib import Path
from tqdm import tqdm
import shutil
import time  # <--- 导入 time 模块
import sys  # <--- 导入 sys 模块 (确保使用正确的 Python 解释器)

# --- 配置日志 ---
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger(__name__)

# 支持的视频文件扩展名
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

    for root, dirs, files in os.walk(input_dir):
        current_root_abs = os.path.normpath(os.path.abspath(root))

        if normalized_output_skip_path and current_root_abs.startswith(normalized_output_skip_path):
            logger.debug(f"Skipping scan of output directory: {root}")
            dirs[:] = []
            continue

        for file in files:
            if file.startswith('.'):
                continue
            if any(file.lower().endswith(ext) for ext in SUPPORTED_VIDEO_EXTENSIONS):
                video_files.append(os.path.join(root, file))
    logger.info(f"Found {len(video_files)} video file(s).")
    return video_files


def run_transnet_inference(video_path, transnet_script_path, model_dir, working_directory="."):
    """
    Runs TransNetV2 inference to get shot boundaries.
    Returns the path to the '.scenes.txt' file.
    """
    logger.info(f"Running TransNetV2 inference on: {video_path}")
    video_filename = os.path.basename(video_path)
    base_name = os.path.splitext(video_filename)[0]

    # --- Pre-cleanup: 尝试删除与该视频相关的旧输出文件 ---
    # 目标是 TransNetV2 实际创建的文件名（如果它在视频旁边写入）
    # 以及工作目录中的目标文件名
    files_to_pre_cleanup_in_original_dir = [
        video_path + ".scenes.txt",
        video_path + ".predictions.txt",
        video_path + ".vis.png"
    ]
    for old_file_path in files_to_pre_cleanup_in_original_dir:
        if os.path.exists(old_file_path):
            try:
                os.remove(old_file_path)
                logger.info(f"Pre-emptively removed old file from original video location: {old_file_path}")
            except OSError as e:
                logger.warning(f"Could not pre-emptively remove old file {old_file_path}: {e}")

    files_to_pre_cleanup_in_working_dir = [
        os.path.join(working_directory, f"{base_name}.scenes.txt"),
        os.path.join(working_directory, f"{base_name}.predictions.txt"),
        os.path.join(working_directory, f"{base_name}.vis.png")
    ]
    for old_file_path in files_to_pre_cleanup_in_working_dir:
        if os.path.exists(old_file_path):
            try:
                os.remove(old_file_path)
                logger.info(f"Pre-emptively removed old file from working directory: {old_file_path}")
            except OSError as e:
                logger.warning(f"Could not pre-emptively remove old file {old_file_path}: {e}")
    # --- 预清理结束 ---

    python_executable = sys.executable  # 使用当前环境的 Python 解释器
    command = [
        python_executable, transnet_script_path,
        video_path,
        "--weights", model_dir
    ]
    logger.debug(f"TransNetV2 command: {' '.join(command)}")

    process = None
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=working_directory)
        stdout_bytes, stderr_bytes = process.communicate(timeout=3600)  # Increased timeout

        process_stdout = stdout_bytes.decode(errors='ignore')
        process_stderr = stderr_bytes.decode(errors='ignore')

        if process.returncode != 0:
            logger.error(f"TransNetV2 inference failed for {video_filename} (Return Code: {process.returncode}):")
            if process_stdout.strip(): logger.error(f"STDOUT: {process_stdout.strip()}")
            if process_stderr.strip(): logger.error(f"STDERR: {process_stderr.strip()}")
            return None

        logger.info(f"TransNetV2 inference successful for {video_filename} (exit code {process.returncode}).")
        if process_stdout.strip():
            logger.info(f"TransNetV2 STDOUT for {video_filename}:\n{process_stdout.strip()}")
        if process_stderr.strip():
            logger.warning(
                f"TransNetV2 STDERR for {video_filename} (though exit code was {process.returncode}):\n{process_stderr.strip()}")

    except subprocess.TimeoutExpired:
        logger.error(f"TransNetV2 inference timed out for {video_filename}.")
        if process:
            process.kill()
            try:
                # 尝试获取超时前的部分输出
                stdout_bytes, stderr_bytes = process.communicate(timeout=5)  # 短暂超时获取输出
                process_stdout_timeout = stdout_bytes.decode(errors='ignore').strip()
                process_stderr_timeout = stderr_bytes.decode(errors='ignore').strip()
                if process_stdout_timeout:
                    logger.error(f"STDOUT (on timeout): {process_stdout_timeout}")
                if process_stderr_timeout:
                    logger.error(f"STDERR (on timeout): {process_stderr_timeout}")
            except Exception as e_comm:
                logger.error(f"Error getting output after timeout kill for {video_filename}: {e_comm}")
        return None
    except Exception as e:
        logger.error(f"Exception during TransNetV2 inference for {video_filename}: {e}", exc_info=True)
        return None

    # --- 文件查找和移动逻辑 ---
    target_scenes_file_in_working_dir = os.path.join(working_directory, f"{base_name}.scenes.txt")
    target_predictions_file_in_working_dir = os.path.join(working_directory, f"{base_name}.predictions.txt")
    expected_scenes_file_in_original_dir = video_path + ".scenes.txt"
    expected_predictions_file_in_original_dir = video_path + ".predictions.txt"
    scenes_file_found_path = None

    # 优先检查工作目录（如果 transnetv2.py 被修改为直接输出到 cwd）
    if os.path.exists(target_scenes_file_in_working_dir):
        logger.info(f"Found scenes file directly in working directory: {target_scenes_file_in_working_dir}")
        scenes_file_found_path = target_scenes_file_in_working_dir
        if not os.path.exists(target_predictions_file_in_working_dir) and \
                os.path.exists(expected_predictions_file_in_original_dir):
            try:
                shutil.move(expected_predictions_file_in_original_dir, target_predictions_file_in_working_dir)
                logger.info(
                    f"Moved predictions file from original dir to working dir: {target_predictions_file_in_working_dir}")
            except Exception as e_mv_pred:
                logger.warning(
                    f"Could not move predictions file {expected_predictions_file_in_original_dir} to {target_predictions_file_in_working_dir}: {e_mv_pred}")
    # 否则，检查原始视频目录并移动
    elif os.path.exists(expected_scenes_file_in_original_dir):
        logger.info(f"Found scenes file in original video directory: {expected_scenes_file_in_original_dir}")
        try:
            shutil.move(expected_scenes_file_in_original_dir, target_scenes_file_in_working_dir)
            logger.info(f"Moved scenes file to: {target_scenes_file_in_working_dir}")
            scenes_file_found_path = target_scenes_file_in_working_dir

            if os.path.exists(expected_predictions_file_in_original_dir):
                try:
                    shutil.move(expected_predictions_file_in_original_dir, target_predictions_file_in_working_dir)
                    logger.info(f"Moved predictions file to: {target_predictions_file_in_working_dir}")
                except Exception as e_mv_pred2:
                    logger.warning(
                        f"Could not move predictions file {expected_predictions_file_in_original_dir} to {target_predictions_file_in_working_dir}: {e_mv_pred2}")
            else:
                logger.info(
                    f"Predictions file {expected_predictions_file_in_original_dir} not found in original directory.")
        except Exception as e:
            logger.error(
                f"Failed to move scenes file from '{expected_scenes_file_in_original_dir}' to '{target_scenes_file_in_working_dir}': {e}")
            return None
    else:
        logger.error(f"Scenes file not found in working directory ({target_scenes_file_in_working_dir}) "
                     f"nor in original video directory ({expected_scenes_file_in_original_dir}).")
        logger.info(f"Check if TransNetV2 script '{transnet_script_path}' produced output for '{video_path}'.")
        return None

    return scenes_file_found_path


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
                if not stripped_line:
                    continue

                parts = stripped_line.split()
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    start_frame = int(parts[0])
                    end_frame = int(parts[1])

                    if start_frame < 0:
                        logger.warning(
                            f"Invalid start_frame {start_frame} < 0 in {scenes_file_path} line {line_number}. Clamping to 0.")
                        start_frame = 0

                    if total_frames > 0:
                        if end_frame >= total_frames:
                            logger.warning(
                                f"End_frame {end_frame} from scenes file is >= total_frames {total_frames} in {scenes_file_path} line {line_number}. Clamping to {total_frames - 1}.")
                            end_frame = total_frames - 1
                    elif total_frames == 0:  # Video has no frames
                        if start_frame == 0 and end_frame == 0:
                            pass  # Allow (0,0) for a 0-frame video
                        else:
                            logger.warning(
                                f"Invalid frame {start_frame}-{end_frame} for video with 0 total_frames in {scenes_file_path} line {line_number}. Skipping shot.")
                            continue

                    if start_frame > end_frame:  # This check should be after potential clamping
                        logger.warning(
                            f"Invalid shot (start_frame {start_frame} > end_frame {end_frame}) in {scenes_file_path} line {line_number} after potential clamping. Skipping shot.")
                        continue
                    shots.append((start_frame, end_frame))
                else:
                    logger.warning(
                        f"Malformed line in scenes file '{scenes_file_path}' line {line_number}: '{stripped_line}'. Expected two integers separated by space.")
    except Exception as e:
        logger.error(f"Error reading or parsing scenes file {scenes_file_path}: {e}", exc_info=True)
        return []

    if not shots:
        logger.warning(
            f"No valid shots derived from scenes file: {scenes_file_path}. Assuming single shot for the entire video.")
        if total_frames is not None and total_frames > 0:
            shots.append((0, total_frames - 1))
    else:
        shots.sort(key=lambda x: x[0])
        logger.info(
            f"Detected {len(shots)} shots for {os.path.basename(scenes_file_path)} (start_frame, end_frame_inclusive): {shots}")
    return shots


def cut_video_into_shots(video_path, shots, video_output_dir, padding_ms=500,
                         hwaccel=None, video_codec_gpu=None):
    """
    Cuts the video into shots using ffmpeg, with optional GPU acceleration.
    The start and end of each shot are REDUCED by padding_ms.
    """
    video_basename = Path(video_path).stem
    logger.info(f"Starting to cut {len(shots)} shots for video: {video_basename}, REDUCING each end by {padding_ms}ms.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Could not open video {video_path} for properties. Skipping cutting.")
        return
    fps = cap.get(cv2.CAP_PROP_FPS)
    video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if not fps or fps <= 0:  # Check if fps is None, 0, or negative
        logger.error(f"Could not determine valid FPS ({fps}) for {video_path}. Skipping reduction cut.")
        return
    if video_total_frames == 0:
        logger.error(f"Video {video_path} has 0 frames. Skipping cutting.")
        return

    reduction_frames = round(padding_ms / 1000 * fps)

    shot_cut_times = []

    for i, (start_frame, end_frame) in enumerate(tqdm(shots, desc=f"Cutting shots for {video_basename}", unit="shot")):
        shot_cut_start_time = time.perf_counter()
        start_frame = int(start_frame)
        end_frame = int(end_frame)

        target_start_frame = start_frame + reduction_frames
        target_end_frame = end_frame - reduction_frames

        if target_end_frame < target_start_frame:
            logger.warning(
                f"Shot {i + 1} (original: {start_frame}-{end_frame}) is too short to apply {padding_ms}ms reduction "
                f"from both ends (would result in invalid segment: {target_start_frame}-{target_end_frame}). "
                f"Original duration: {(end_frame - start_frame + 1) / fps:.2f}s. Skipping this shot."
            )
            continue

        final_start_frame = max(0, target_start_frame)
        final_start_frame = min(final_start_frame, video_total_frames - 1)
        final_end_frame = min(video_total_frames - 1, target_end_frame)
        final_end_frame = max(0, final_end_frame)

        if final_end_frame < final_start_frame:
            logger.warning(
                f"Shot {i + 1} (original: {start_frame}-{end_frame}) became invalid after reduction and clamping: "
                f"intended reduced ({target_start_frame}-{target_end_frame}), "
                f"clamped to ({final_start_frame}-{final_end_frame}). Skipping this shot."
            )
            continue

        output_shot_filename = f"{video_basename}_shot_{i + 1:03d}.mp4"
        output_shot_path = os.path.join(video_output_dir, output_shot_filename)

        logger.debug(
            f"Preparing to cut shot {i + 1}: original ({start_frame}-{end_frame}), "
            f"target reduced frames ({final_start_frame}-{final_end_frame}) -> {output_shot_path}")

        ffmpeg_command = ["ffmpeg"]

        if hwaccel:
            ffmpeg_command.extend(["-hwaccel", hwaccel])
            # logger.info(f"Using hardware acceleration for decoding: {hwaccel}") # Logged once per video

        ffmpeg_command.extend(["-loglevel", "error"])
        ffmpeg_command.extend(["-i", video_path])

        select_filter_vf = f"select='between(n,{final_start_frame},{final_end_frame})',setpts=PTS-STARTPTS"
        select_filter_af = f"aselect='between(n,{final_start_frame},{final_end_frame})',asetpts=PTS-STARTPTS"

        ffmpeg_command.extend(["-vf", select_filter_vf])
        ffmpeg_command.extend(["-af", select_filter_af])

        if video_codec_gpu:
            # logger.info(f"Using GPU video encoder: {video_codec_gpu}") # Logged once per video
            ffmpeg_command.extend(["-c:v", video_codec_gpu])
            if "videotoolbox" in video_codec_gpu:
                ffmpeg_command.extend(["-b:v", "8M"])
            elif "nvenc" in video_codec_gpu:
                ffmpeg_command.extend(["-preset", "fast", "-cq", "23"])
        else:
            ffmpeg_command.extend([
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "23",
            ])

        ffmpeg_command.extend([
            "-c:a", "aac",
            "-y",
            output_shot_path
        ])

        logger.debug(f"Executing ffmpeg command: {' '.join(ffmpeg_command)}")

        process = None
        try:
            process = subprocess.Popen(ffmpeg_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout_bytes, stderr_bytes = process.communicate(timeout=300)

            stdout = stdout_bytes.decode(errors='ignore')
            stderr = stderr_bytes.decode(errors='ignore')

            if process.returncode != 0:
                logger.error(f"ffmpeg failed for shot {output_shot_filename} (Return Code: {process.returncode}):")
                if stderr.strip(): logger.error(f"FFMPEG STDERR: {stderr.strip()}")
                if stdout.strip(): logger.error(f"FFMPEG STDOUT: {stdout.strip()}")
            else:
                logger.info(f"Successfully created {output_shot_filename}")
                if stderr.strip():
                    logger.warning(f"FFMPEG STDERR (on success for {output_shot_filename}): {stderr.strip()}")


        except subprocess.TimeoutExpired:
            logger.error(f"ffmpeg timed out for shot {output_shot_filename}.")
            if process:
                process.kill()
                try:
                    stdout_bytes, stderr_bytes = process.communicate(timeout=5)
                    if stdout_bytes.decode(errors='ignore').strip():
                        logger.error(f"FFMPEG STDOUT (on timeout kill): {stdout_bytes.decode(errors='ignore').strip()}")
                    if stderr_bytes.decode(errors='ignore').strip():
                        logger.error(f"FFMPEG STDERR (on timeout kill): {stderr_bytes.decode(errors='ignore').strip()}")
                except Exception as e_comm_kill:
                    logger.error(
                        f"Error getting output after ffmpeg timeout kill for {output_shot_filename}: {e_comm_kill}")
        except Exception as e:
            logger.error(f"Exception during ffmpeg processing for shot {output_shot_filename}: {e}", exc_info=True)

        shot_cut_end_time = time.perf_counter()
        shot_cut_times.append(shot_cut_end_time - shot_cut_start_time)

    if shot_cut_times:
        avg_shot_time = sum(shot_cut_times) / len(shot_cut_times)
        logger.info(f"Average time per shot cut for {video_basename}: {avg_shot_time:.2f} seconds.")
        logger.info(f"Total time for cutting all shots for {video_basename}: {sum(shot_cut_times):.2f} seconds.")
    logger.info(f"Finished cutting shots for video: {video_basename}")


if __name__ == "__main__":
    overall_start_time = time.perf_counter()  # 脚本总开始时间

    parser = argparse.ArgumentParser(
        description="Process videos using TransNetV2 to detect shot boundaries and cut the videos into shots, with optional GPU acceleration for ffmpeg.")
    parser.add_argument("input_source", help="Path to a directory containing video files to process.")
    parser.add_argument("--transnet_script", required=False, default="inference/transnetv2.py",
                        help="Path to the transnetv2.py script.")
    parser.add_argument("--model_dir", required=False, default="inference/transnetv2-weights",
                        help="Path to the TransNetV2 model directory.")
    parser.add_argument("--output_dir", required=False, default="./r_gpu_output",
                        help="Base directory to output processed videos. A subdirectory will be created for each video.")
    parser.add_argument("--log_file", required=False, default="my_processing_gpu_log.txt",
                        help="Path to the log file.")
    parser.add_argument("--padding_ms", type=int, default=500,
                        help="Amount in milliseconds to REDUCE from the start and end of each detected shot. Default is 500ms.")
    parser.add_argument("--hwaccel", default=None,
                        help="Specify ffmpeg hardware acceleration method for DECODING (e.g., videotoolbox, cuda, qsv, vaapi).")
    parser.add_argument("--video_codec_gpu", default=None,
                        help="Specify GPU video ENCODER for ffmpeg (e.g., h264_videotoolbox, hevc_videotoolbox, h264_nvenc). Overrides default libx264 CPU encoding.")

    args = parser.parse_args()

    # --- 日志文件设置 ---
    log_file_path = args.log_file
    log_dir = os.path.dirname(log_file_path)
    if log_dir and not os.path.exists(log_dir):
        try:
            os.makedirs(log_dir, exist_ok=True)  # exist_ok=True 避免并发问题
        except OSError as e:
            # 处理潜在的并发创建目录问题
            if not os.path.isdir(log_dir):
                logger.error(f"Failed to create log directory {log_dir}: {e}")
                # 可以选择退出或仅回退到控制台日志记录
                # exit(1)

    # 创建一个file handler，将日志写入文件
    # 确保之前的 handlers 被移除，以避免重复日志 (如果脚本被多次调用或在Jupyter等环境中)
    for handler in logger.handlers[:]:
        if isinstance(handler, logging.FileHandler):
            logger.removeHandler(handler)
            handler.close()

    try:
        file_handler = logging.FileHandler(log_file_path, encoding='utf-8', mode='a')  # 追加模式
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                                      datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        logger.error(f"Failed to set up file logging to {log_file_path}: {e}. Logging to console only.")

    logger.info("GPU Accelerated Script started.")
    logger.info(f"Arguments: {args}")

    timings = {
        "total_script_time": 0,
        "find_video_files_time": 0,
        "videos_processed": 0,
        "per_video_processing_times": [],
        "get_total_frames_times": [],
        "run_transnet_inference_times": [],
        "parse_scenes_file_times": [],
        "cut_video_into_shots_times": []
    }

    input_source = args.input_source
    transnet_script = args.transnet_script
    model_dir = args.model_dir
    output_dir = args.output_dir

    # 检查依赖路径
    if not os.path.exists(input_source):
        logger.error(f"Input source directory/file does not exist: {input_source}")
        exit(1)
    if not os.path.exists(transnet_script):
        logger.error(f"TransNet script not found: {transnet_script}")
        exit(1)
    if not os.path.exists(model_dir):
        logger.error(f"Model directory not found: {model_dir}")
        exit(1)

    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Created base output directory: {output_dir}")
    else:
        logger.info(f"Base output directory already exists: {output_dir}")

    # --- 查找视频文件 ---
    find_files_start_time = time.perf_counter()
    video_files = find_video_files(input_source, output_dir_to_skip=output_dir)
    timings["find_video_files_time"] = time.perf_counter() - find_files_start_time
    logger.info(f"Time taken for find_video_files: {timings['find_video_files_time']:.2f} seconds.")

    if not video_files:
        logger.warning("No video files found to process in the input source (excluding the output directory).")
    else:
        logger.info(f"Processing {len(video_files)} video(s)...")
        if args.hwaccel:
            logger.info(f"Attempting to use ffmpeg hardware acceleration for DECODING: {args.hwaccel}")
        if args.video_codec_gpu:
            logger.info(f"Attempting to use GPU video ENCODER for ffmpeg: {args.video_codec_gpu}")

    for video_path in video_files:
        video_processing_start_time = time.perf_counter()
        try:
            video_basename = Path(video_path).stem
            logger.info(f"--- Starting processing for video: {video_path} ---")

            video_processing_dir = os.path.join(output_dir, f"{video_basename}_processing_temp")
            video_final_output_dir = os.path.join(output_dir, video_basename)

            if not os.path.exists(video_processing_dir):
                os.makedirs(video_processing_dir)
            if not os.path.exists(video_final_output_dir):
                os.makedirs(video_final_output_dir)
            else:
                logger.info(f"Cleaning up existing shots in {video_final_output_dir}")
                for item in os.listdir(video_final_output_dir):
                    if item.startswith(f"{video_basename}_shot_") and item.endswith(".mp4"):
                        try:
                            os.remove(os.path.join(video_final_output_dir, item))
                        except OSError as e:
                            logger.warning(f"Could not remove old shot {item}: {e}")

            # --- 获取总帧数 ---
            get_frames_start_time = time.perf_counter()
            total_frames = get_total_frames(video_path)
            get_frames_time = time.perf_counter() - get_frames_start_time
            timings["get_total_frames_times"].append(get_frames_time)
            logger.info(f"Time taken for get_total_frames for {video_basename}: {get_frames_time:.2f} seconds.")

            if total_frames is None or total_frames <= 0:
                logger.error(
                    f"Cannot process video {video_path} as it has no frames ({total_frames}) or could not be read. Skipping.")
                continue
            logger.info(f"Total frames in {os.path.basename(video_path)}: {total_frames}")

            # --- TransNetV2 推理 ---
            transnet_start_time = time.perf_counter()
            scenes_file = run_transnet_inference(video_path, transnet_script, model_dir,
                                                 working_directory=video_processing_dir)
            transnet_time = time.perf_counter() - transnet_start_time
            timings["run_transnet_inference_times"].append(transnet_time)
            logger.info(f"Time taken for run_transnet_inference for {video_basename}: {transnet_time:.2f} seconds.")

            if scenes_file is None:
                logger.error(f"Failed to get scenes file for {video_path}. Skipping this video.")
                if os.path.exists(video_processing_dir):
                    try:
                        shutil.rmtree(video_processing_dir)
                        logger.info(f"Cleaned up temporary directory: {video_processing_dir}")
                    except Exception as e_rm:
                        logger.error(f"Error removing temporary directory {video_processing_dir}: {e_rm}")
                continue

            # --- 解析场景文件 ---
            parse_scenes_start_time = time.perf_counter()
            shots = parse_scenes_file(scenes_file, total_frames)
            parse_scenes_time = time.perf_counter() - parse_scenes_start_time
            timings["parse_scenes_file_times"].append(parse_scenes_time)
            logger.info(f"Time taken for parse_scenes_file for {video_basename}: {parse_scenes_time:.2f} seconds.")

            if not shots:
                logger.warning(f"No shots to cut for {video_path} after parsing scenes file. Skipping cutting.")
            else:
                # --- 剪辑视频 ---
                cut_video_start_time = time.perf_counter()
                cut_video_into_shots(video_path, shots, video_final_output_dir,
                                     padding_ms=args.padding_ms,
                                     hwaccel=args.hwaccel,
                                     video_codec_gpu=args.video_codec_gpu)
                cut_video_time = time.perf_counter() - cut_video_start_time
                timings["cut_video_into_shots_times"].append(cut_video_time)
                logger.info(f"Time taken for cut_video_into_shots for {video_basename}: {cut_video_time:.2f} seconds.")

            if os.path.exists(video_processing_dir):
                try:
                    shutil.rmtree(video_processing_dir)
                    logger.info(f"Cleaned up temporary TransNetV2 output directory: {video_processing_dir}")
                except Exception as e_rm:
                    logger.error(f"Error removing temporary TransNetV2 output directory {video_processing_dir}: {e_rm}")

            video_processing_time = time.perf_counter() - video_processing_start_time
            timings["per_video_processing_times"].append(video_processing_time)
            logger.info(
                f"--- Finished processing for video: {video_path}. Time taken: {video_processing_time:.2f} seconds ---")
            timings["videos_processed"] += 1

        except Exception as e:
            logger.error(f"An unexpected error occurred while processing {video_path}: {e}", exc_info=True)
            # 即使发生错误，也记录到目前为止的视频处理时间
            video_processing_time = time.perf_counter() - video_processing_start_time
            timings["per_video_processing_times"].append(video_processing_time)  # 记录部分时间
            logger.info(
                f"--- Partial processing for video {video_path} before error. Time taken: {video_processing_time:.2f} seconds ---")

    overall_end_time = time.perf_counter()
    timings["total_script_time"] = overall_end_time - overall_start_time

    logger.info("--- BENCHMARK SUMMARY ---")
    logger.info(f"Total script execution time: {timings['total_script_time']:.2f} seconds.")
    logger.info(f"Time for finding video files: {timings['find_video_files_time']:.2f} seconds.")
    logger.info(f"Number of videos processed: {timings['videos_processed']}")

    if timings["get_total_frames_times"]:
        avg_get_frames = sum(timings["get_total_frames_times"]) / len(timings["get_total_frames_times"])
        logger.info(f"Average time for get_total_frames per video: {avg_get_frames:.2f} seconds.")
    if timings["run_transnet_inference_times"]:
        avg_transnet = sum(timings["run_transnet_inference_times"]) / len(timings["run_transnet_inference_times"])
        logger.info(f"Average time for run_transnet_inference per video: {avg_transnet:.2f} seconds.")
    if timings["parse_scenes_file_times"]:
        avg_parse_scenes = sum(timings["parse_scenes_file_times"]) / len(timings["parse_scenes_file_times"])
        logger.info(f"Average time for parse_scenes_file per video: {avg_parse_scenes:.2f} seconds.")
    if timings["cut_video_into_shots_times"]:
        avg_cut_video = sum(timings["cut_video_into_shots_times"]) / len(timings["cut_video_into_shots_times"])
        logger.info(f"Average time for cut_video_into_shots per video: {avg_cut_video:.2f} seconds.")
    if timings["per_video_processing_times"]:
        avg_per_video = sum(timings["per_video_processing_times"]) / len(timings["per_video_processing_times"])
        logger.info(f"Average total processing time per video: {avg_per_video:.2f} seconds.")

    logger.info("All processing complete.")
