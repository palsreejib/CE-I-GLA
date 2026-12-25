"""Sonification v3: log remap into 1-4 kHz at n_fft 1024. Remap copied unchanged from notebooks/sonification_v3_dataset.ipynb."""
import cv2
import librosa
import numpy as np
import soundfile as sf


def frequency_remap(spectrogram, sr=22050, n_fft=1024, target_low=1000.0, target_high=4000.0):
    """
    Warps a linear-frequency magnitude spectrogram so ALL of its structural
    content is compressed into the [target_low, target_high] Hz band.

    f_new = a * log(f_old + 1) + b   maps [0, sr/2] -> [target_low, target_high]

    We need the INVERSE (a "pull"/backward mapping): for every output bin
    whose true physical frequency falls in the target band, ask "which
    original frequency warped TO here?" and interpolate that value in.
    Bins outside the band are left at zero (silence).
    """
    n_bins, n_frames = spectrogram.shape
    freq_axis = np.linspace(0, sr / 2, n_bins)  # true Hz of each bin, 0..11025

    b = target_low
    a = (target_high - target_low) / np.log(freq_axis[-1] + 1)

    remapped = np.zeros_like(spectrogram)
    in_band = (freq_axis >= target_low) & (freq_axis <= target_high)
    f_true = freq_axis[in_band]

    f_source = np.exp((f_true - b) / a) - 1.0
    src_bin_pos = np.clip(f_source / (sr / n_fft), 0, n_bins - 1)

    src_bins = np.arange(n_bins)
    for t in range(n_frames):
        remapped[in_band, t] = np.interp(src_bin_pos, src_bins, spectrogram[:, t])

    return remapped, a, b


def image_to_spectrogram_audio(image_path, output_audio="output.wav", sr=22050, n_fft_out=1024, seed=42):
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

    # Log remap into 1-4 kHz
    spectrogram_linear, a, b = frequency_remap(spectrogram_linear, sr=sr, n_fft=n_fft_out)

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
