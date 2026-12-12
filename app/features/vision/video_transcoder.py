import io
import logging
import os
import tempfile
from fractions import Fraction
from pathlib import Path

import av

from app.features.vision.video_utils import (
    CorruptedVideoError,
    _resolved_video_path,
    sample_video_frames,
)

logger = logging.getLogger(__name__)


def _even_scaled_dimensions(width: int, height: int, max_edge: int = 1280) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise CorruptedVideoError("Invalid video frame dimensions.")
    scale = min(1.0, max_edge / max(width, height))
    out_w = max(2, int(width * scale) & ~1)
    out_h = max(2, int(height * scale) & ~1)
    return out_w, out_h


def extract_video_thumbnail_jpeg(
    video_bytes: bytes | None = None,
    file_path: str | None = None,
    file_name: str = "video.mp4",
    max_edge: int = 480,
) -> bytes:
    """Extract a representative JPEG poster frame from any readable video container."""
    frame_img = None
    try:
        frames, _w, _h = sample_video_frames(
            video_bytes=video_bytes,
            file_path=file_path,
            file_name=file_name,
            max_frames=1,
        )
        if frames:
            frame_img = frames[0][1]
    except CorruptedVideoError:
        frame_img = None

    if frame_img is None:
        with _resolved_video_path(file_path=file_path, video_bytes=video_bytes, file_name=file_name) as src_path:
            try:
                with av.open(str(src_path)) as container:
                    if not container.streams.video:
                        raise CorruptedVideoError("File contains no video track.")
                    for packet in container.demux(container.streams.video[0]):
                        for frame in packet.decode():
                            frame_img = frame.to_image()
                            break
                        if frame_img is not None:
                            break
            except CorruptedVideoError:
                raise
            except Exception as exc:
                raise CorruptedVideoError(f"Unable to extract video thumbnail: {exc}") from exc

    if frame_img is None:
        raise CorruptedVideoError("No decodable video frames found for thumbnail.")

    poster = frame_img.convert("RGB")
    poster.thumbnail((max_edge, max_edge))
    buf = io.BytesIO()
    poster.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def transcode_to_browser_mp4(
    video_bytes: bytes | None = None,
    file_path: str | None = None,
    file_name: str = "video.mp4",
) -> bytes:
    """Transcode any readable video (e.g., HEVC/H.265, MKV, AVI) into H.264 + AAC MP4."""
    with _resolved_video_path(file_path=file_path, video_bytes=video_bytes, file_name=file_name) as src_path:
        tmp_fd, tmp_name = tempfile.mkstemp(prefix="dmr_h264_", suffix=".mp4")
        os.close(tmp_fd)
        out_path = Path(tmp_name)

        try:
            with av.open(str(src_path)) as in_container:
                if not in_container.streams.video:
                    raise CorruptedVideoError("File contains no video track.")

                in_video = in_container.streams.video[0]
                in_audio = in_container.streams.audio[0] if in_container.streams.audio else None

                out_w, out_h = _even_scaled_dimensions(in_video.width, in_video.height)
                avg_rate = in_video.average_rate or Fraction(30, 1)
                if float(avg_rate) <= 0 or float(avg_rate) > 120:
                    avg_rate = Fraction(30, 1)

                with av.open(
                    str(out_path),
                    mode="w",
                    format="mp4",
                    options={"movflags": "+faststart"},
                ) as out_container:
                    out_video = out_container.add_stream("libx264", rate=avg_rate)
                    out_video.width = out_w
                    out_video.height = out_h
                    out_video.pix_fmt = "yuv420p"
                    out_video.options = {"preset": "veryfast", "crf": "23"}

                    out_audio = None
                    resampler = None
                    if in_audio is not None:
                        raw_rate = in_audio.sample_rate or 44100
                        sample_rate = (
                            raw_rate
                            if raw_rate in {16000, 22050, 24000, 32000, 44100, 48000}
                            else 44100
                        )
                        out_audio = out_container.add_stream("aac", rate=sample_rate)
                        resampler = av.AudioResampler(
                            format="fltp",
                            layout="stereo",
                            rate=sample_rate,
                        )

                    last_video_pts: int | None = None
                    audio_samples = 0
                    video_tb = out_video.codec_context.time_base or (Fraction(1, 1) / avg_rate)
                    audio_tb = (
                        (out_audio.codec_context.time_base or Fraction(1, sample_rate))
                        if out_audio is not None
                        else None
                    )
                    streams_to_decode = [in_video] + ([in_audio] if in_audio is not None else [])
                    for packet in in_container.demux(streams_to_decode):
                        if packet.dts is None and packet.pts is None:
                            continue
                        if packet.stream == in_video:
                            for frame in packet.decode():
                                scaled = frame.reformat(width=out_w, height=out_h, format="yuv420p")
                                if frame.pts is not None and in_video.time_base is not None:
                                    next_pts = round(float(frame.pts * in_video.time_base / video_tb))
                                else:
                                    next_pts = 0 if last_video_pts is None else last_video_pts + 1
                                if last_video_pts is not None and next_pts <= last_video_pts:
                                    next_pts = last_video_pts + 1
                                last_video_pts = next_pts
                                scaled.pts = next_pts
                                scaled.time_base = video_tb
                                for out_pkt in out_video.encode(scaled):
                                    out_container.mux(out_pkt)
                        elif in_audio is not None and out_audio is not None and resampler is not None and audio_tb is not None and packet.stream == in_audio:
                            for aframe in packet.decode():
                                for resampled in resampler.resample(aframe):
                                    resampled.pts = audio_samples
                                    resampled.time_base = audio_tb
                                    audio_samples += resampled.samples
                                    for out_pkt in out_audio.encode(resampled):
                                        out_container.mux(out_pkt)

                    for out_pkt in out_video.encode(None):
                        out_container.mux(out_pkt)
                    if out_audio is not None and resampler is not None and audio_tb is not None:
                        for resampled in resampler.resample(None):
                            resampled.pts = audio_samples
                            resampled.time_base = audio_tb
                            audio_samples += resampled.samples
                            for out_pkt in out_audio.encode(resampled):
                                out_container.mux(out_pkt)
                        for out_pkt in out_audio.encode(None):
                            out_container.mux(out_pkt)

            result = out_path.read_bytes()
            if not result:
                raise CorruptedVideoError("Transcoded video output is empty.")
            return result
        except CorruptedVideoError:
            raise
        except Exception as exc:
            logger.exception("Video transcoding failed for %s", file_name)
            raise CorruptedVideoError(f"Unable to transcode video: {exc}") from exc
        finally:
            out_path.unlink(missing_ok=True)
