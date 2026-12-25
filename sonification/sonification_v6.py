"""Sonification v6: LINEAR remap into 1-4 kHz.

v6 uses n_fft_out=4096. v6_8192 is this same file run with n_fft_out=8192, to compare with v5.
"""
import cv2
import librosa
import numpy as np
import soundfile as sf


def frequency_remap_linear(spectrogram, sr=22050, n_fft_out=4096, target_low=1000.0, target_high=4000.0):
    """
    Same as v5's frequency_remap_hires, except for ONE line: the curve.

    v5: f_new = a * log(f_old + 1) + b      -> top half of the image squeezed into the last 223 Hz
    v6: f_new = 1000 + 3000 * f_old / 11025 -> every image row is the same 5.86 Hz apart
    """
    n_src, n_frames = spectrogram.shape
    n_bins_out = n_fft_out // 2 + 1

    freq_axis_src = np.linspace(0, sr / 2, n_src)     # 0..11025 Hz, one value per image row

    # ============ NEW in v6: straight line instead of a log curve ============
    f_new = target_low + (target_high - target_low) * freq_axis_src / freq_axis_src[-1]
    # ============ END NEW ============
    dst_pos = f_new / (sr / n_fft_out)                # target Hz -> output bin

    boundaries = (dst_pos[:-1] + dst_pos[1:]) / 2.0   # midpoint between neighbouring rows

    remapped = np.zeros((n_bins_out, n_frames), dtype=spectrogram.dtype)
    freq_axis_out = np.linspace(0, sr / 2, n_bins_out)
    in_band = (freq_axis_out >= target_low) & (freq_axis_out <= target_high)

    for d in np.where(in_band)[0]:
        src_lo, src_hi = np.searchsorted(boundaries, [d - 0.5, d + 0.5])
        src_lo = min(src_lo, n_src - 1)
        src_hi = min(max(src_hi, src_lo + 1), n_src)
        remapped[d, :] = spectrogram[src_lo:src_hi, :].mean(axis=0)

    return remapped


def image_to_spectrogram_audio(image_path, output_audio="output.wav", sr=22050, n_fft_out=4096, seed=42):
    # Load image in grayscale
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Image not found or invalid path.")

    # Resize: 513 rows (frequency) x 128 columns (time)
    image = cv2.resize(image, (128, 513))

    # Normalize to [0, 1] and flip vertically (spectrograms use bottom-to-top frequency)
    image_normalized = np.flipud(image.astype(np.float32) / 255.0)

    # Convert image to dB-scaled "spectrogram", then back to linear amplitude
    spectrogram_db = librosa.amplitude_to_db(image_normalized + 1e-7, ref=np.max)
    spectrogram_linear = librosa.db_to_amplitude(spectrogram_db)

    # Linear remap into 1-4 kHz
    spectrogram_linear = frequency_remap_linear(spectrogram_linear, sr=sr, n_fft_out=n_fft_out)

    # Reconstruct audio
    audio = librosa.griffinlim(
        spectrogram_linear,
        n_iter=32,
        n_fft=n_fft_out,
        hop_length=n_fft_out // 2,
        win_length=n_fft_out,
        random_state=seed          # same starting phase every run, so results repeat
    )

    # Save as WAV, at the same peak loudness for every version
    audio = audio * (0.99 / max(np.abs(audio).max(), 1e-9))
    sf.write(str(output_audio), audio, sr)
