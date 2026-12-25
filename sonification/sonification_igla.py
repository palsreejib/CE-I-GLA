"""IGLA: the published method. The image is used directly as the spectrogram, with no remap (0-11025 Hz)."""
import cv2
import librosa
import numpy as np
import soundfile as sf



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
