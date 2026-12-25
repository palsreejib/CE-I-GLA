"""Sonification v5: log remap into 1-4 kHz at n_fft 8192. Remap copied unchanged from notebooks/sonification_v5_dataset.ipynb."""
import cv2
import librosa
import numpy as np
import soundfile as sf


def frequency_remap_hires(spectrogram, sr=22050, n_fft_out=4096, target_low=1000.0, target_high=4000.0):
    """
    Same log curve as frequency_remap (f_new = a*log(f_old+1)+b), source and
    destination resolution decoupled via n_fft_out. Forward push + midpoint
    ownership - every source row contributes, nothing silently skipped.
    """
    n_src, n_frames = spectrogram.shape
    n_bins_out = n_fft_out // 2 + 1

    freq_axis_src = np.linspace(0, sr / 2, n_src)

    b = target_low
    a = (target_high - target_low) / np.log(freq_axis_src[-1] + 1)

    f_new = a * np.log(freq_axis_src + 1) + b
    dst_pos = f_new / (sr / n_fft_out)

    boundaries = (dst_pos[:-1] + dst_pos[1:]) / 2.0

    remapped = np.zeros((n_bins_out, n_frames), dtype=spectrogram.dtype)
    freq_axis_out = np.linspace(0, sr / 2, n_bins_out)
    in_band = (freq_axis_out >= target_low) & (freq_axis_out <= target_high)

    for d in np.where(in_band)[0]:
        src_lo, src_hi = np.searchsorted(boundaries, [d - 0.5, d + 0.5])
        src_lo = min(src_lo, n_src - 1)
        src_hi = min(max(src_hi, src_lo + 1), n_src)
        remapped[d, :] = spectrogram[src_lo:src_hi, :].mean(axis=0)

    return remapped, a, b


def image_to_spectrogram_audio(image_path, output_audio="output.wav", sr=22050, n_fft_out=8192, seed=42):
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

    # Log remap into 1-4 kHz, output sized by n_fft_out
    spectrogram_linear, a, b = frequency_remap_hires(spectrogram_linear, sr=sr, n_fft_out=n_fft_out)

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
