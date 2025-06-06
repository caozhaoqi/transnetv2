import os
import sys  # 引入 sys 以便使用 sys.stderr
import numpy as np
import tensorflow as tf


class TransNetV2:

    def __init__(self, model_dir=None):
        if model_dir is None:
            model_dir = os.path.join(os.path.dirname(__file__), "transnetv2-weights/")
            if not os.path.isdir(model_dir):
                raise FileNotFoundError(f"[TransNetV2] ERROR: {model_dir} is not a directory.")
            else:
                print(f"[TransNetV2] Using weights from {model_dir}.")

        self._input_size = (27, 48, 3)
        try:
            self._model = tf.saved_model.load(model_dir)
        except OSError as exc:
            raise IOError(f"[TransNetV2] It seems that files in {model_dir} are corrupted or missing. "
                          f"Re-download them manually and retry. For more info, see: "
                          f"https://github.com/soCzech/TransNetV2/issues/1#issuecomment-647357796") from exc

    def predict_raw(self, frames: np.ndarray):
        assert len(frames.shape) == 5 and frames.shape[2:] == self._input_size, \
            "[TransNetV2] Input shape must be [batch, frames, height, width, 3]."
        frames = tf.cast(frames, tf.float32)

        logits, dict_ = self._model(frames)
        single_frame_pred = tf.sigmoid(logits)
        all_frames_pred = tf.sigmoid(dict_["many_hot"])

        return single_frame_pred, all_frames_pred

    def predict_frames(self, frames: np.ndarray):
        assert len(frames.shape) == 4 and frames.shape[1:] == self._input_size, \
            "[TransNetV2] Input shape must be [frames, height, width, 3]."

        def input_iterator():
            # return windows of size 100 where the first/last 25 frames are from the previous/next batch
            # the first and last window must be padded by copies of the first and last frame of the video
            no_padded_frames_start = 25
            no_padded_frames_end = 25 + 50 - (len(frames) % 50 if len(frames) % 50 != 0 else 50)  # 25 - 74

            start_frame = np.expand_dims(frames[0], 0)
            end_frame = np.expand_dims(frames[-1], 0)
            padded_inputs = np.concatenate(
                ([start_frame] * no_padded_frames_start) + [frames] + ([end_frame] * no_padded_frames_end), 0
            )

            ptr = 0
            while ptr + 100 <= len(padded_inputs):
                out = padded_inputs[ptr:ptr + 100]
                ptr += 50
                yield out[np.newaxis]

        predictions = []

        # 在循环外部初始化处理帧数的计数器
        processed_frames_count = 0

        for inp in input_iterator():
            single_frame_pred, all_frames_pred = self.predict_raw(inp)
            predictions.append((single_frame_pred.numpy()[0, 25:75, 0],
                                all_frames_pred.numpy()[0, 25:75, 0]))

            processed_frames_count = min(len(predictions) * 50, len(frames))
            print("\r[TransNetV2] Processing video frames {}/{}".format(
                processed_frames_count, len(frames)
            ), end="")

        # 确保即使视频帧数少于一个批次，也会打印最终的换行符
        if len(frames) > 0:  # 只有在有帧的情况下才打印换行，避免空视频也打印
            print("")

        single_frame_pred_list = [single_ for single_, all_ in predictions]
        all_frames_pred_list = [all_ for single_, all_ in predictions]

        if not single_frame_pred_list:  # 如果 predictions 为空 (例如，视频帧数非常少)
            # 根据 frames 的长度创建一个全零的预测数组
            # 这确保了即使没有通过迭代器处理任何内容，也会返回正确形状的数组
            # （尽管对于非常短的视频，这可能仍然不是理想的，但至少避免了 concatenate 空列表的错误）
            print(
                f"[TransNetV2 WARNING] No predictions generated from input_iterator for a video of length {len(frames)}. Returning zeros.",
                file=sys.stderr)
            empty_preds_shape = (len(frames),)  # 或者 (0,) 如果 len(frames) 是 0
            if len(frames) == 0:  # 处理0帧视频的极端情况
                return np.array([]), np.array([])
            return np.zeros(empty_preds_shape, dtype=np.float32), np.zeros(empty_preds_shape, dtype=np.float32)

        single_frame_pred_concatenated = np.concatenate(single_frame_pred_list)
        all_frames_pred_concatenated = np.concatenate(all_frames_pred_list)

        return single_frame_pred_concatenated[:len(frames)], all_frames_pred_concatenated[
                                                             :len(frames)]  # remove extra padded frames

    def predict_video(self, video_fn: str):
        try:
            import ffmpeg
        except ModuleNotFoundError:
            raise ModuleNotFoundError("For `predict_video` function `ffmpeg` needs to be installed in order to extract "
                                      "individual frames from video file. Install `ffmpeg` command line tool and then "
                                      "install python wrapper by `pip install ffmpeg-python`.")

        print("[TransNetV2] Extracting frames from {}".format(video_fn))
        video_stream, err = None, None  # Initialize

        try:
            process = (
                ffmpeg
                .input(video_fn)
                .output("pipe:", format="rawvideo", pix_fmt="rgb24", s="48x27")
                .run_async(pipe_stdout=True, pipe_stderr=True)
            )
            video_stream, err = process.communicate()  # Get output after process finishes

            if process.returncode != 0:
                print(
                    f"[TransNetV2 ERROR] ffmpeg process failed for {os.path.basename(video_fn)} with exit code {process.returncode}.",
                    file=sys.stderr)
                if err:
                    print(f"[TransNetV2 ERROR] ffmpeg stderr:\n{err.decode(errors='ignore')}", file=sys.stderr)
                return np.array([]), np.array([]), np.array([])  # Return empty arrays indicating failure

            if err:  # Even if return code is 0, check stderr
                # Not all messages on stderr are errors, but log them as warnings
                # Filter out common non-error messages if necessary, or log all for debugging
                decoded_err = err.decode(errors='ignore').strip()
                if decoded_err:  # Only print if there's actual content
                    print(
                        f"[TransNetV2 WARNING] ffmpeg stderr for {os.path.basename(video_fn)} (exit code {process.returncode}):\n{decoded_err}",
                        file=sys.stderr)

            if not video_stream:
                print(
                    f"[TransNetV2 ERROR] ffmpeg produced no video stream for {os.path.basename(video_fn)}. Cannot proceed.",
                    file=sys.stderr)
                return np.array([]), np.array([]), np.array([])  # Return empty

        except ffmpeg.Error as e_ffmpeg:  # Catch ffmpeg's own errors
            print(f"[TransNetV2 ERROR] ffmpeg.Error during frame extraction for {os.path.basename(video_fn)}:",
                  file=sys.stderr)
            if hasattr(e_ffmpeg, 'stderr') and e_ffmpeg.stderr:
                print(e_ffmpeg.stderr.decode(errors='ignore'), file=sys.stderr)
            else:
                print(str(e_ffmpeg), file=sys.stderr)
            return np.array([]), np.array([]), np.array([])  # Return empty
        except Exception as e_generic_ffmpeg:  # Catch other potential errors during ffmpeg processing
            print(
                f"[TransNetV2 ERROR] Generic exception during ffmpeg processing for {os.path.basename(video_fn)}: {e_generic_ffmpeg}",
                file=sys.stderr)
            return np.array([]), np.array([]), np.array([])  # Return empty

        if video_stream is None:  # Should have been caught above, but as a safeguard
            print(f"[TransNetV2 ERROR] video_stream is None after ffmpeg processing for {os.path.basename(video_fn)}.",
                  file=sys.stderr)
            return np.array([]), np.array([]), np.array([])

        try:
            video = np.frombuffer(video_stream, np.uint8).reshape([-1, 27, 48, 3])
        except ValueError as e_reshape:
            print(
                f"[TransNetV2 ERROR] Failed to reshape video_stream for {os.path.basename(video_fn)}. Stream length: {len(video_stream)}. Error: {e_reshape}",
                file=sys.stderr)
            return np.array([]), np.array([]), np.array([])

        if video.shape[0] == 0:
            print(
                f"[TransNetV2 ERROR] Extracted 0 frames from {os.path.basename(video_fn)} after ffmpeg. Cannot proceed.",
                file=sys.stderr)
            return np.array([]), np.array([]), np.array([])  # Return empty

        return (video, *self.predict_frames(video))

    @staticmethod
    def predictions_to_scenes(predictions: np.ndarray, threshold: float = 0.5):
        if predictions is None or predictions.size == 0:  # Handle empty or None predictions
            print(
                "[TransNetV2 DEBUG] predictions_to_scenes received empty or None predictions. Returning empty scenes.",
                file=sys.stderr)
            return np.array([], dtype=np.int32)  # Return empty array of correct type

        predictions = (predictions > threshold).astype(np.uint8)

        scenes = []
        t, t_prev, start = -1, 0, 0
        for i, t_current_frame_pred in enumerate(predictions):  # Renamed 't' to avoid conflict
            if t_prev == 1 and t_current_frame_pred == 0:
                start = i
            if t_prev == 0 and t_current_frame_pred == 1 and i != 0:
                scenes.append([start, i])
            t_prev = t_current_frame_pred

        # After loop, check if the video ends in a shot (t_prev will be 0 if it ended with a transition, or 1 if it ended mid-shot)
        # The original logic for 'if t == 0:' was based on the last prediction value.
        # If the last prediction was 0 (meaning it's part of a shot that started earlier)
        if t_prev == 0 and len(predictions) > 0:  # Ensure there was at least one prediction
            # If start is not the beginning of the video and a shot has started
            if start < len(predictions):  # Make sure start is a valid index
                scenes.append([start, len(predictions) - 1])  # Shot goes to the end

        # just fix if all predictions are 1 (no transitions found, so one scene from start to end)
        # or if all predictions are 0 (also one scene from start to end, after fixing start to 0)
        if not scenes and len(predictions) > 0:  # If no scenes were appended and there are predictions
            print(
                "[TransNetV2 DEBUG] No scenes detected by transition logic, assuming single scene for the entire video.",
                file=sys.stderr)
            return np.array([[0, len(predictions) - 1]], dtype=np.int32)

        if not scenes and len(predictions) == 0:  # If no predictions at all
            print("[TransNetV2 DEBUG] No predictions, returning empty scenes array.", file=sys.stderr)
            return np.array([], dtype=np.int32)

        return np.array(scenes, dtype=np.int32)

    @staticmethod
    def visualize_predictions(frames: np.ndarray, predictions):
        from PIL import Image, ImageDraw

        if frames is None or frames.size == 0:
            print("[TransNetV2 WARNING] visualize_predictions received no frames. Skipping visualization.",
                  file=sys.stderr)
            return None  # Or a placeholder image

        if isinstance(predictions, np.ndarray):
            predictions = [predictions]

        # Filter out None or empty prediction arrays
        valid_predictions = []
        for p_arr in predictions:
            if p_arr is not None and p_arr.size > 0:
                valid_predictions.append(p_arr)

        if not valid_predictions:
            print(
                "[TransNetV2 WARNING] visualize_predictions received no valid prediction arrays. Skipping visualization.",
                file=sys.stderr)
            return None  # Or a placeholder image
        predictions = valid_predictions

        ih, iw, ic = frames.shape[1:]
        width = 25

        # pad frames so that length of the video is divisible by width
        # pad frames also by len(predictions) pixels in width in order to show predictions
        pad_with = width - len(frames) % width if len(frames) % width != 0 else 0
        # Ensure pad_with is not negative if len(frames) is 0
        pad_with = max(0, pad_with)

        # Pad frames, ensuring frames is not empty
        if frames.size > 0:
            frames = np.pad(frames, [(0, pad_with), (0, 1), (0, len(predictions)), (0, 0)])
        else:  # Should not happen if caught earlier, but as a safeguard
            return None

        predictions = [np.pad(x, (0, pad_with)) for x in predictions]
        height = len(frames) // width

        if height == 0 or width == 0:  # Avoid division by zero or empty reshape
            print("[TransNetV2 WARNING] Cannot create visualization due to zero height or width after padding.",
                  file=sys.stderr)
            return None

        img = frames.reshape([height, width, ih + 1, iw + len(predictions), ic])
        img = np.concatenate(np.split(
            np.concatenate(np.split(img, height, axis=0), axis=2)[0], width, axis=1  # Corrected axis for split
        ), axis=2)[0, :-1]

        img = Image.fromarray(img)
        draw = ImageDraw.Draw(img)

        # iterate over all frames
        for i, pred_tuple in enumerate(zip(*predictions)):  # pred_tuple contains predictions for frame i
            x_base, y_base = i % width, i // width  # Top-left corner of the frame in the grid
            x_offset, y_offset = x_base * (iw + len(predictions)) + iw, y_base * (
                    ih + 1) + ih - 1  # Bottom-right of frame content, before prediction lines

            # we can visualize multiple predictions per single frame
            for j, p_value in enumerate(pred_tuple):  # j is prediction type index, p_value is its value
                color = [0, 0, 0]
                # Cycle through R, G, B for different prediction types
                color[j % 3] = 255  # Use j for color to distinguish prediction types

                value_scaled = round(p_value * (ih - 1))  # Scale prediction to frame height
                if value_scaled != 0:
                    # Draw line upwards from the bottom edge of the frame visualization area
                    draw.line((x_offset + j, y_offset, x_offset + j, y_offset - value_scaled), fill=tuple(color),
                              width=1)
        return img


def main():
    import argparse  # Already imported sys

    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=str, nargs="+", help="path to video files to process")
    parser.add_argument("--weights", type=str, default=None,
                        help="path to TransNet V2 weights, tries to infer the location if not specified")
    parser.add_argument('--visualize', action="store_true",
                        help="save a png file with prediction visualization for each extracted video")
    args = parser.parse_args()

    try:
        model = TransNetV2(args.weights)
    except Exception as e_model_load:
        print(f"[TransNetV2 CRITICAL] Failed to load TransNetV2 model: {e_model_load}", file=sys.stderr)
        sys.exit(1)  # Exit if model fails to load

    for file in args.files:
        print(f"[TransNetV2 INFO] Processing file: {file}", file=sys.stderr)
        # This pre-check is fine, but the calling script test_and_cut_video.py now also does pre-cleanup
        if os.path.exists(file + ".predictions.txt") or os.path.exists(file + ".scenes.txt"):
            print(f"[TransNetV2] {file}.predictions.txt or {file}.scenes.txt already exists. "
                  f"Skipping video {file}.", file=sys.stderr)
            continue

        try:
            video_frames, single_frame_predictions, all_frame_predictions = \
                model.predict_video(file)

            # --- Debugging: Check outputs of predict_video ---
            if video_frames is None or video_frames.size == 0:
                print(
                    f"[TransNetV2 ERROR] predict_video returned no frames for {os.path.basename(file)}. Cannot save outputs.",
                    file=sys.stderr)
                continue  # Skip to next file
            if single_frame_predictions is None or single_frame_predictions.size == 0:
                print(
                    f"[TransNetV2 ERROR] predict_video returned no single_frame_predictions for {os.path.basename(file)}. Cannot save outputs.",
                    file=sys.stderr)
                continue  # Skip to next file
            # all_frame_predictions can sometimes be legitimately empty if single_frame_predictions is also empty.

            print(f"[TransNetV2 DEBUG] Returned from predict_video for {os.path.basename(file)}.", file=sys.stderr)
            print(f"[TransNetV2 DEBUG]   video_frames shape: {video_frames.shape}", file=sys.stderr)
            print(f"[TransNetV2 DEBUG]   single_frame_predictions shape: {single_frame_predictions.shape}",
                  file=sys.stderr)
            print(f"[TransNetV2 DEBUG]   all_frame_predictions shape: {all_frame_predictions.shape}", file=sys.stderr)
            # --- End Debugging ---

            predictions = np.stack([single_frame_predictions, all_frame_predictions], 1)
            predictions_filepath = file + ".predictions.txt"
            try:
                np.savetxt(predictions_filepath, predictions, fmt="%.6f")
                print(f"[TransNetV2 DEBUG] Attempted to save predictions to {predictions_filepath}", file=sys.stderr)
                if not os.path.exists(predictions_filepath):
                    print(
                        f"[TransNetV2 CRITICAL DEBUG] Saved predictions but file {predictions_filepath} does NOT exist!",
                        file=sys.stderr)
                else:
                    print(f"[TransNetV2 DEBUG] File {predictions_filepath} successfully created.", file=sys.stderr)
            except Exception as e_pred_save:
                print(f"[TransNetV2 ERROR] Exception saving predictions file {predictions_filepath}: {e_pred_save}",
                      file=sys.stderr)
                continue  # Skip to next file if saving predictions fails

            scenes = model.predictions_to_scenes(single_frame_predictions)
            print(
                f"[TransNetV2 DEBUG] Scenes array for {os.path.basename(file)} (shape: {scenes.shape if scenes is not None else 'None'}):\n{scenes}",
                file=sys.stderr)

            if scenes is None or scenes.size == 0:  # Check if scenes array is empty
                print(f"[TransNetV2 WARNING] Scenes array is empty or None for {os.path.basename(file)}. "
                      f"No .scenes.txt will be saved, or it might be empty.", file=sys.stderr)
                # Depending on desired behavior, you might 'continue' here or let np.savetxt handle an empty array.
                # np.savetxt with an empty array will create an empty file.
                # If an empty scenes file is problematic for the parent script, handle it here.
                # For now, let it try to save, which will result in an empty file if scenes is empty.

            scenes_filepath = file + ".scenes.txt"
            try:
                np.savetxt(scenes_filepath, scenes, fmt="%d")
                print(f"[TransNetV2 DEBUG] Attempted to save scenes to {scenes_filepath}", file=sys.stderr)
                if os.path.exists(scenes_filepath):
                    print(f"[TransNetV2 DEBUG] File {scenes_filepath} successfully created.", file=sys.stderr)
                    # Optionally, check file size or content for empty scenes
                    if scenes is not None and scenes.size == 0 and os.path.getsize(scenes_filepath) == 0:
                        print(f"[TransNetV2 DEBUG] {scenes_filepath} is empty as expected for empty scenes array.",
                              file=sys.stderr)
                    elif scenes is not None and scenes.size > 0 and os.path.getsize(scenes_filepath) == 0:
                        print(
                            f"[TransNetV2 WARNING] {scenes_filepath} is unexpectedly empty despite non-empty scenes array.",
                            file=sys.stderr)

                else:
                    print(
                        f"[TransNetV2 CRITICAL DEBUG] Saved scenes but file {scenes_filepath} does NOT exist afterwards!",
                        file=sys.stderr)
            except Exception as e_save:
                print(f"[TransNetV2 ERROR] Exception during np.savetxt for .scenes.txt ({scenes_filepath}): {e_save}",
                      file=sys.stderr)
                continue  # Skip to next file if saving scenes fails

            if args.visualize:
                vis_filepath = file + ".vis.png"
                if os.path.exists(vis_filepath):
                    print(f"[TransNetV2] {vis_filepath} already exists. "
                          f"Skipping visualization of video {file}.", file=sys.stderr)
                    # continue # This continue was inside the loop for 'file in args.files'
                else:
                    print(f"[TransNetV2 DEBUG] Attempting to visualize predictions for {os.path.basename(file)}",
                          file=sys.stderr)
                    pil_image = model.visualize_predictions(
                        video_frames, predictions=(single_frame_predictions, all_frame_predictions))

                    if pil_image:
                        try:
                            pil_image.save(vis_filepath)
                            print(f"[TransNetV2 DEBUG] Saved visualization to {vis_filepath}", file=sys.stderr)
                        except Exception as e_vis_save:
                            print(f"[TransNetV2 ERROR] Exception saving visualization {vis_filepath}: {e_vis_save}",
                                  file=sys.stderr)
                    else:
                        print(f"[TransNetV2 WARNING] Visualization not generated for {os.path.basename(file)}.",
                              file=sys.stderr)

        except Exception as e_video_processing:
            print(f"[TransNetV2 ERROR] Unhandled exception during processing of video {file}: {e_video_processing}",
                  file=sys.stderr)
            # Optionally, re-raise or sys.exit(1) if this should halt the script
            # For now, it will just print the error and attempt the next file.

    print("[TransNetV2 INFO] Finished processing all files.", file=sys.stderr)


if __name__ == "__main__":
    main()
