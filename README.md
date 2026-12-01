# Bird Call Species Classifier ML Program


## About the project
This project is an end-to-end bird-call audio classifier 
built for a dataset of 3-second .wav clips. It trains on 
a large set of audio files in concurrency with a text file that
categorizes each file. The program extracts acoustic features 
from each clip and trains a fast linear SVM to predict the 
category (species of bird) for unseen audio.

## What it does
* Loads and standardizes audio
  * Reads `.wav`, converts to mono float, resamples to 32 kHz, pads/trims to exactly 3.0 seconds.
  * Optional pre-emphasis filtering to boost high-frequency content.
* Feature extraction pipeline
  * Computes STFT power spectrum.
  * Builds a Mel filterbank, which is cached to turn into Mel energies.
  * Applies PCEN (Per-Channel Energy Normalization) for robustness to loudness/noise variation.
  * Converts to log-PCEN Mel.
  * Computes MFCCs from log-PCEN Mel.
  * Selects “most bird-like” frames by keeping the top percentile of frames, with a minimum frame count, emphasizing higher Mel bands.
  * Adds delta + delta-delta statistics for both log-PCEN Mel and MFCC. This captures temporal dynamics.
  * Adds global spectral descriptors (centroid, bandwidth, rolloff, flatness)
  * Adds simple time-domain features (zero-crossing rate, RMS, peak)
* Model Training
  * Using a StandardScalar to train a LinearSVM
  * Trains on all files in the `train` folder, referencing data from the `train.csv` file.
* Prediction and output
  * Inferences on all files in the `test` folder.
  * Writes predictions to the `result.csv` file.

### Requirements
* Python >= `3.11`
* Packages included in `requirements.txt` file
* (Anaconda for easy installation)

### Install dependencies
Create and activate virtual environment:
```sh
python -m venv .venv
```

Activate virtual environment:
```sh
source .venv/Scripts/activate
```

Install packages:
```sh
python -m pip install -r requirements.txt
```

Run project:
```sh
python main.py
```

### PyTorch classifier

To train a small CPU neural network on the same extracted bird-call features,
install the optional dependency and choose the PyTorch classifier:

```sh
python -m pip install -r requirements-pytorch.txt
python main.py --classifier torch
```

`python main.py` continues to use the existing linear SVM. Both choices read
`train.csv` and audio files from `train/`, predict on `test/`, and write
`result.csv`. The PyTorch model uses scaled numeric features, two linear
layers with ReLU, cross-entropy loss, and Adam. It accepts a dense feature
matrix and trains on the CPU. The audio files are not included in this GitHub
repository, so both modes require you to provide `train/` and `test/`.

## Folder Structure
  ```
  final/
  │
  ├── main.py - main script for training
  │
  ├── config.py - holds configuration for training
  │
  ├── model.py - create the model itself
  │
  ├── utils.py - contains various utility functions
  ```

## Purpose and Workflow:

The script implements an audio classification pipeline for the 3-second clips representing either bird calls or background noise. It reads training labels from train.csv, loads the corresponding train_<ID>.wav files, converts each clip into a fixed-length numeric feature vector and trains a linear Support Vector Machine (SVM) classifier. After training, it processes test_<ID>.wav files the same way, predicts a label per clip, and writes the results to submission.csv in the required "# ID,Label" format.

## Data access and ordering:

Training examples are identified by IDs from train.csv and each ID is mapped to its audio file by filename convention (train_<ID>.wav) and its category under Label from train.csv. During testing, all test files matching test_*.wav are collected and sorted by the numeric ID embedded in the filename so the output is produced in increasing-ID order. The output is written to the submission.csv file. 

## Audio standardization (input normalization):

Each WAV file is converted to mono floating point audio (stereo is averaged to mono, integer PCM is scaled to a float range roughly around [- 1, 1]). All clips are resampled to a fixed target sampling rate of 32 kHz to make frequency representations consistent across files. The waveform is then forced to exactly 3.0 seconds by truncation or zero-padding, and a pre-emphasis filter is applied to boost higher frequencies, which often coincide with bird calls.

## Time-frequency representation (STFT power):

First, the audio waveform is chopped into overlapping windows. This helps because smooth sound changes are accounted for over time. For each slice, the script runs a FFT (Fast Fourier Transform), which gives information about what frequencies exist in the slice and how strong they are. The program uses power, which is the strength of the frequency. The script then reuses certain parameters that are used for every audio file. For example, each slice of the audio file is multiplied by a Hann window to reduce edge artifacts. Since the window is constant, the script stores it so there’s no need to recompute it.

## Mel energies and PCEN for robustness:

After FFT, the script analyzes the energy at every frequency. Instead of treating every frequency separately, the script groups them into frequency bands using a mel filterbank. This method converts Hz into mel bands, which makes the audio smaller and smoother, helping runtime. The script then applies PCEN (Per Channel Energy Normalization), which equalizes the audio in certain ways. In the script, PCEN is used to reduce the values of noises that are too loud, so that they’re not mistaken for bird calls. Afterwards, the script applies a logarithmic transformation to compress large differences and make it easier for the model to handle big ranges of statistics. 

## Focusing on informative frames:

Instead of summarizing all time frames equally, the script scores frames using normalized variability across mel bands and emphasizes higher frequency content. It retains only the top-scoring fraction of frames (with a minimum number kept) as "bird-like" frames, aiming to reduce the influence of silence or random background and concentrate features on moments most likely to contain calls.

## Feature vector construction (what the model learns from):

For selected frames, the script summarizes the log PCEN mel representation using per band statistics such as mean and standard deviation. The script then computes MFCC’s, which represent the overall shape of the spectrum. This is done through locating the center of energy, calculating bandwidth, rolloff and flatness. The script also analyzes changes in frequency using deltas. This is done to capture bird call patterns specific to certain species. 

## Model training and inference strategy:

The model uses feature standardization (zero-mean, unit-variance scaling) followed by a linear SVM (LinearSVC) with configured regularization strength and iteration limits. Training features are extracted in parallel to speed up processing, then the classifier is fit on the full training feature matrix. For the test set, the script processes files in batches to keep memory usage controlled, extracts features in parallel per batch, predicts labels for that batch and writes the rows immediately to submission.csv. This batching and streaming output approach improves practical runtime and avoids storing the entire test feature matrix in memory.
