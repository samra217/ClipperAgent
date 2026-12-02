import numpy as np
import librosa
import os
import json


import numpy as np
import librosa

SR, HOP, N_BINS, STEPS_PER_BIN = 16000, 512, 100, 20
L = N_BINS * STEPS_PER_BIN  # 2000

                          # (14, 2000)


def fetch_MFCC(file_name):
    return np.load("data_insamling/mfcc/"+file_name+".npy")

def fetch_audio(file_name):
    y, sr = librosa.load("data_insamling/audio/"+file_name+".wav")
    return y,sr

def fetch_RMS(file_name):
    return np.load("data_insamling/RMS/"+file_name+"_rms.npy")

def fetch_heatmap(file_name):
    with open("data_insamling/heatmaps/"+file_name+".json", "r") as file:
        data_json = json.load(file)
        data = []
        for dict in data_json:
            data.append(dict["value"])
        return np.array(data)

def fetch_transcript(file_name):
    with open("data_insamling/transcripts/"+file_name+".json", "r") as file:
        data_json = json.load(file)
        data = []
        for dict in data_json:
            data.append(dict["segments"])
        return np.array(data)

def fetch_sound_features(file_name):
    return np.load("data_insamling/features/"+file_name+"_sounds.npz")["X"]

def fetch_text_features(file_name):
    return np.load("data_insamling/features/"+file_name+"_text.npz")["X"]




def build_input() -> np.ndarray:
    xs= []
    for file_name in sorted(os.listdir("data_insamling/audio/")):
        file_name = file_name[:-4]
        mfcc = fetch_MFCC(file_name)
        rms = fetch_RMS(file_name)
        sound_features = fetch_sound_features(file_name)
        text_features = fetch_text_features(file_name)
        #transcript = fetch_transcript(file_name)
        rms_db = librosa.amplitude_to_db(rms, ref=np.max, top_db=None)          # (1, T)
        x = np.concatenate([mfcc, rms_db], axis=0)                 #  (14, T)

    
       


    # medelpoolning till fast längd L
        edges = np.linspace(0, x.shape[1], L + 1).astype(int)
        x = np.stack([x[:, a:max(b, a + 1)].mean(axis=1)
                  for a, b in zip(edges[:-1], edges[1:])], axis=1)

        x = np.concatenate([x, sound_features, text_features], axis=0)  # (14+527+N_text, L)
        # z-normalisering per feature inom videon
        x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-8)
        xs.append(x)
        
    return np.array(xs)

def build_output() -> np.ndarray:
    y = []
    for file_name in sorted(os.listdir("data_insamling/heatmaps/")):
        file_name = file_name[:-5]
        y.append(fetch_heatmap(file_name))
    return np.array(y)

if __name__ == "__main__":
    x = build_input() 
    y = build_output()
    print(x.shape)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    np.save("training_data.npy", x)
   
    print(y.shape)
    np.save("y.npy",y)

    