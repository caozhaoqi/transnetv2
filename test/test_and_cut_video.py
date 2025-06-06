# -*- coding: utf-8 -*-
"""
Time:     2025/6/7 10:00  # 修改为实际时间
Author:   ZhaoQi Cao(Clara)
Version:  V 1.1 # 版本更新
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
from pathlib import Path # 用于更方便地处理路径
from tqdm import tqdm # 用于进度条

# --- 配置日志 ---
# 可以根据需要调整日志级别和格式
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

def run_transnet_inference(video_path, transnet_script_path, model_dir, working_directory="."):
    """
    Runs TransNetV2 inference to get shot boundaries.
    Returns the path to the '.scenes.txt' file.
    The .scenes.txt file is expected to be in the working_directory.
    """
    logger.info(f"Running TransNetV2 inference on: {video_path}")
    video_filename = os.path.basename(video_path)

    # --- 修改这里：将 --model_dir 改为 --weights ---
    command = [
        "python", transnet_script_path,
        video_path, # TransNetV2脚本通常接受绝对或相对路径
        "--weights", model_dir # <--- 将 --model_dir 改为 --weights
        # 注意：TransNetV2脚本可能会将输出文件直接保存在其当前工作目录或视频文件所在目录
        # 我们假设它输出到调用此命令的 working_directory
    ]
    # --- 修改结束 ---

    try:
        # 使用 Popen 以便更好地控制，并设置 cwd
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=working_directory)
        stdout, stderr = process.communicate(timeout=600) # 添加超时，例如10分钟

        if process.returncode != 0:
            logger.error(f"TransNetV2 inference failed for {video_filename}:")
            logger.error(f"STDOUT: {stdout.decode(errors='ignore')}")
            logger.error(f"STDERR: {stderr.decode(errors='ignore')}")
            return None
        logger.info(f"TransNetV2 inference successful for {video_filename}.")
    except subprocess.TimeoutExpired:
        logger.error(f"TransNetV2 inference timed out for {video_filename}.")
        process.kill()
        stdout, stderr = process.communicate()
        logger.error(f"STDOUT (on timeout): {stdout.decode(errors='ignore')}")
        logger.error(f"STDERR (on timeout): {stderr.decode(errors='ignore')}")
        return None
    except Exception as e:
        logger.error(f"Exception during TransNetV2 inference for {video_filename}: {e}")
        return None

    # TransNetV2 通常会在其工作目录下生成 scenes.txt 文件，文件名基于输入视频
    base_name = os.path.splitext(video_filename)[0]
    # scenes_file_path 应该在 working_directory 中查找
    scenes_file_path = os.path.join(working_directory, f"{base_name}.scenes.txt")

    if not os.path.exists(scenes_file_path):
        logger.error(f"Scenes file not found after inference: {scenes_file_path}")
        # 额外的检查：有时脚本可能将文件输出到视频的原始目录
        original_video_dir_scenes_file = os.path.join(os.path.dirname(video_path), f"{base_name}.scenes.txt")
        if os.path.exists(original_video_dir_scenes_file):
            logger.info(f"Found scenes file in original video directory: {original_video_dir_scenes_file}")
            # 如果需要，可以将文件移动或复制到 working_directory，或者直接使用这个路径
            # 为简单起见，如果 TransNetV2 脚本行为固定，最好让它输出到指定位置
            # 这里我们假设它应该在 working_directory
            # 如果不是，可能需要调整 TransNetV2 脚本或此处的逻辑
            return original_video_dir_scenes_file # 或者复制/移动后返回新路径
        return None

    return scenes_file_path

# ... (其他函数和 main 函数保持不变) ...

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
        with open(scenes_file_path, 'r', encoding='utf-8') as f: # 指定编码
            # 过滤掉非数字行和空行，并转换为整数
            raw_lines = f.readlines()
            transition_frames = []
            for line in raw_lines:
                stripped_line = line.strip()
                if stripped_line.isdigit():
                    transition_frames.append(int(stripped_line))
                elif stripped_line: # 如果行不为空但也不是数字，记录一下
                    logger.warning(f"Non-digit line found in scenes file '{scenes_file_path}': '{stripped_line}'")

    except Exception as e:
        logger.error(f"Error reading or parsing scenes file {scenes_file_path}: {e}")
        return []


    if not transition_frames:
        logger.warning(f"No valid transition frames found in scenes file: {scenes_file_path}. Assuming single shot for video.")
        # 确保 total_frames > 0
        if total_frames > 0:
            shots.append((0, total_frames - 1))
        else:
            logger.error(f"Total frames is {total_frames}, cannot create a single shot.")
        return shots

    # 确保帧列表已排序，尽管 TransNetV2 通常会输出有序列表
    transition_frames.sort()

    # 确保 0 是第一个镜头的开始（如果不存在）
    if not transition_frames or transition_frames[0] != 0:
        transition_frames.insert(0, 0)

    # 去重，以防万一
    unique_transition_frames = []
    if transition_frames:
        unique_transition_frames.append(transition_frames[0])
        for frame in transition_frames[1:]:
            if frame > unique_transition_frames[-1]: # 只添加严格递增的帧
                unique_transition_frames.append(frame)
    transition_frames = unique_transition_frames


    for i in range(len(transition_frames)):
        start_frame = transition_frames[i]
        # 确保 start_frame 不超过视频总帧数
        if start_frame >= total_frames and total_frames > 0 : # 如果视频有帧但起始帧超了
            logger.warning(f"Start frame {start_frame} is beyond total frames {total_frames-1}. Skipping remaining shots.")
            break
        if total_frames == 0 and start_frame > 0: # 如果视频本身0帧
             logger.warning(f"Start frame {start_frame} for a video with 0 total frames. Skipping.")
             break


        if i + 1 < len(transition_frames):
            # 下一个转换点的前一帧是当前镜头的结束帧
            end_frame = transition_frames[i + 1] - 1
        else:
            # 最后一个镜头到视频的末尾
            end_frame = total_frames - 1

        # 再次校验，确保 end_frame 不超过视频总帧数，并且不小于 start_frame
        if end_frame >= total_frames and total_frames > 0:
            end_frame = total_frames -1

        if end_frame >= start_frame and total_frames > 0 :  # 确保是有效的镜头并且视频有内容
            shots.append((start_frame, end_frame))
        elif total_frames > 0 : # 只有当视频有帧时，无效镜头才值得警告
            logger.warning(f"Invalid shot detected or video has 0 frames: start_frame {start_frame}, end_frame {end_frame} (total_frames: {total_frames}). Skipping.")

    if shots:
        logger.info(f"Detected {len(shots)} shots for {os.path.basename(scenes_file_path)} (start_frame, end_frame_inclusive): {shots}")
    else:
        logger.warning(f"No shots were derived from {os.path.basename(scenes_file_path)}.")
    return shots


def cut_video_into_shots(video_path, shots, video_output_dir):
    """
    Cuts the video into shots using ffmpeg based on frame numbers.
    Saves shots into the video_specific output directory.
    """
    # video_output_dir 应该是已经创建好的特定于该视频的输出目录
    # if not os.path.exists(video_output_dir):
    #     os.makedirs(video_output_dir)
    #     logger.info(f"Created output directory for video: {video_output_dir}")

    video_basename = Path(video_path).stem # 使用 pathlib 获取无扩展名的文件名

    logger.info(f"Starting to cut {len(shots)} shots for video: {video_basename}")
    for i, (start_frame, end_frame) in enumerate(tqdm(shots, desc=f"Cutting shots for {video_basename}", unit="shot")):
        # 确保帧号是整数
        start_frame = int(start_frame)
        end_frame = int(end_frame)

        output_shot_filename = f"{video_basename}_shot_{i + 1:03d}.mp4"
        output_shot_path = os.path.join(video_output_dir, output_shot_filename)

        logger.debug(f"Preparing to cut shot {i + 1}: frames {start_frame}-{end_frame} -> {output_shot_path}")

        # 使用 ffmpeg 的 select 过滤器进行帧精确切割
        # 'between(n,start_frame,end_frame)' n 是帧号 (0索引)
        # setpts=PTS-STARTPTS 重置新剪辑的时间戳
        # 使用 -an 暂时禁用音频，如果需要音频，需要同步选择音频帧
        # 或者使用 -async 1 尝试同步音频
        ffmpeg_command = [
            "ffmpeg",
            "-loglevel", "error", # 只输出错误信息，减少控制台噪音
            "-i", video_path,
            "-vf", f"select='between(n,{start_frame},{end_frame})',setpts=PTS-STARTPTS",
            # 如果需要同步音频:
            "-af", f"aselect='between(n,{start_frame},{end_frame})',asetpts=PTS-STARTPTS",
            "-c:v", "libx264",
            "-preset", "ultrafast", # 更快的编码，文件可能稍大
            "-crf", "23", # 质量参数，越低质量越好
            "-c:a", "aac", # 音频编码
            "-y",  # 覆盖输出文件而不询问
            output_shot_path
        ]
        # 对于非常快速但不一定帧精确的剪辑（如果剪切点在关键帧上效果好）：
        # ffmpeg_command = [
        #     "ffmpeg", "-loglevel", "error",
        #     "-i", video_path,
        #     "-ss", str(start_frame / fps), # 需要视频的fps
        #     "-to", str((end_frame + 1) / fps), # 需要视频的fps
        #     "-c", "copy",
        #     "-y", output_shot_path
        # ]
        # 注意：使用 -ss 和 -to 进行时间戳剪辑时，如果 -ss 在 -i 之前，速度快但不精确；如果在 -i 之后，精确但慢。
        # select 过滤器通常是帧精确的推荐方法。

        try:
            # 使用 Popen 以便更好地控制
            process = subprocess.Popen(ffmpeg_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout, stderr = process.communicate(timeout=300) # 为每个镜头剪辑设置超时，例如5分钟

            if process.returncode != 0:
                logger.error(f"ffmpeg failed for shot {output_shot_filename}:")
                # stderr 通常包含 ffmpeg 的错误信息
                logger.error(f"FFMPEG STDERR: {stderr.decode(errors='ignore').strip()}")
                logger.error(f"FFMPEG STDOUT: {stdout.decode(errors='ignore').strip()}") # 有时stdout也有信息
            else:
                logger.info(f"Successfully created {output_shot_filename}")
        except subprocess.TimeoutExpired:
            logger.error(f"ffmpeg timed out for shot {output_shot_filename}.")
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

    # 为当前视频创建一个特定的输出目录
    # 同时也是 TransNetV2 推理的工作目录，以便 .scenes.txt 文件在此生成
    current_video_processing_dir = os.path.join(base_output_dir, video_filename_stem)
    if not os.path.exists(current_video_processing_dir):
        os.makedirs(current_video_processing_dir)
        logger.info(f"Created processing/output directory for this video: {current_video_processing_dir}")

    # 1. 获取总帧数
    total_frames = get_total_frames(video_path)
    if total_frames is None or total_frames == 0:
        logger.error(f"Cannot process video {video_path} as it has no frames or could not be read.")
        return
    logger.info(f"Total frames in {Path(video_path).name}: {total_frames}")

    # 2. 运行 TransNetV2 推理
    # 将 current_video_processing_dir 作为工作目录传递给 TransNetV2
    # 这样 .scenes.txt 文件会生成在这个目录中
    scenes_file_path = run_transnet_inference(video_path, args.transnet_script, args.model_dir,
                                              working_directory=current_video_processing_dir)
    if not scenes_file_path:
        logger.error(f"Failed to get scenes file for {video_path}. Skipping this video.")
        return

    # 3. 解析场景文件以获取镜头边界
    shots = parse_scenes_file(scenes_file_path, total_frames)
    if not shots:
        logger.error(f"No shots detected or parsed for {video_path}. Skipping cutting.")
        return

    # 4. 将视频切割成镜头
    # 镜头片段也输出到 current_video_processing_dir
    cut_video_into_shots(video_path, shots, current_video_processing_dir)

    # 5. 可选：清理中间文件（.scenes.txt 等）
    # 注意：TransNetV2 可能还会生成 .predictions.txt 文件
    # if os.path.exists(scenes_file_path):
    #     try:
    #         os.remove(scenes_file_path)
    #         logger.info(f"Removed intermediate file: {scenes_file_path}")
    #     except OSError as e:
    #         logger.error(f"Error removing file {scenes_file_path}: {e}")
    #
    # predictions_file = os.path.join(current_video_processing_dir, f"{video_filename_stem}.predictions.txt")
    # if os.path.exists(predictions_file):
    #     try:
    #         os.remove(predictions_file)
    #         logger.info(f"Removed intermediate file: {predictions_file}")
    #     except OSError as e:
    #         logger.error(f"Error removing file {predictions_file}: {e}")

    logger.info(f"--- Finished processing for video: {video_path} ---")


def main():
    parser = argparse.ArgumentParser(description="Recursively find videos, run TransNetV2 inference, and cut into shots.")
    parser.add_argument("input_source", type=str,
                        help="Path to the input video file or a directory containing video files.")
    parser.add_argument("--transnet_script", type=str,
                        default="inference/transnetv2_infer.py", # 确保这个路径相对于脚本运行的位置是正确的
                        help="Path to the TransNetV2 inference script.")
    parser.add_argument("--model_dir", type=str,
                        default="checkpoints/TransNetV2", # 确保这个路径是正确的
                        help="Path to the TransNetV2 pre-trained model directory.")
    parser.add_argument("--output_dir", type=str,
                        default="output_video_shots", # 主输出目录
                        help="Base directory to save the cut video shots (subdirectories will be created for each video).")
    parser.add_argument("--log_file", type=str,
                        default="processing_log.txt",
                        help="Path to save the log file.")


    args = parser.parse_args()

    # --- 配置日志文件输出 ---
    file_handler = logging.FileHandler(args.log_file, mode='a', encoding='utf-8') # 追加模式
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                                  datefmt='%Y-%m-%d %H:%M:%S')
    file_handler.setFormatter(formatter)
    logging.getLogger().addHandler(file_handler) # 添加到根logger

    logger.info("Script started.")
    logger.info(f"Arguments: {args}")


    if not os.path.exists(args.transnet_script):
        logger.critical(f"TransNetV2 script not found: {args.transnet_script}")
        return

    if not os.path.exists(args.model_dir):
        logger.critical(f"TransNetV2 model directory not found: {args.model_dir}")
        return

    # 确定输入是单个文件还是目录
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

    # 创建主输出目录（如果不存在）
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        logger.info(f"Created base output directory: {args.output_dir}")

    logger.info(f"Processing {len(video_files_to_process)} video(s)...")
    # 为视频列表处理添加总进度条
    for video_path in tqdm(video_files_to_process, desc="Overall Video Processing Progress", unit="video"):
        try:
            process_single_video(video_path, args, args.output_dir)
        except Exception as e:
            logger.error(f"Unhandled exception during processing of video {video_path}: {e}", exc_info=True)
            # 继续处理下一个视频

    logger.info("All processing complete.")


if __name__ == "__main__":
        # python test_and_cut_video.py "/Users/zg/.mounty/160-8T/可用5.19/已考/未命名文件夹" \
        #        --transnet_script "/Users/zg/PycharmProjects/TransNetV2/inference/transnetv2.py" \
        #        --model_dir "/Users/zg/PycharmProjects/TransNetV2/inference/transnetv2-weights" \
        #        --output_dir "./r" \
        #        --log_file "my_processing_log.txt"
    #
    main()