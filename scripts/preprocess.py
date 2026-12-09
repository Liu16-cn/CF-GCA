import argparse
import json
import glob
import logging
import os
import pickle
import random
import re

import pandas as pd
import soundfile as sf
import tqdm
import numpy as np
import torch
from moviepy.editor import VideoFileClip
from sklearn.model_selection import train_test_split

SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

LABEL_MAP = {
    "ang": 0,
    "hap": 1,
    "sad": 2,
    "neu": 3,
}

logging.getLogger().setLevel(logging.INFO)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)


def export_mp4_to_audio(
    mp4_file: str,
    wav_file: str,
    verbose: bool = False,
):
    """Convert mp4 file to wav file

    Args:
        mp4_file (str): Path to mp4 input file
        wav_file (str): Path to wav output file
        verbose (bool, optional): Whether to print ffmpeg output. Defaults to False.
    """
    try:
        video = VideoFileClip(mp4_file)
    except:
        logging.warning(f"Failed to load {mp4_file}")
        return 0
    audio = video.audio
    audio.write_audiofile(wav_file, verbose=verbose)
    return 1


def write_silent_wav(path: str, sr: int = 16000, duration: float = 1.0):
    """Write a mono silent wav file.

    Used as a fallback when a video is missing or its audio cannot be
    extracted, so the sample (with its transcript and label) is retained
    instead of being dropped.
    """
    n_samples = int(sr * duration)
    silence = np.zeros(n_samples, dtype=np.float32)
    sf.write(path, silence, sr)


def preprocess_IEMOCAP(args):
    data_root = args.data_root
    ignore_length = args.ignore_length

    session_id = list(range(1, 6))

    samples = []
    labels = []
    iemocap2label = LABEL_MAP
    iemocap2label.update({"exc": 1})

    for sess_id in tqdm.tqdm(session_id):
        sess_path = os.path.join(data_root, "Session{}".format(sess_id))
        sess_autio_root = os.path.join(sess_path, "sentences/wav")
        sess_text_root = os.path.join(sess_path, "dialog/transcriptions")
        sess_label_root = os.path.join(sess_path, "dialog/EmoEvaluation")
        label_paths = glob.glob(os.path.join(sess_label_root, "*.txt"))
        for l_path in label_paths:
            l_name = os.path.basename(l_path)
            transcripts_path = os.path.join(sess_text_root, l_name)
            with open(transcripts_path, "r") as f:
                transcripts = f.readlines()
                transcripts = {
                    t.split(":")[0]: t.split(":")[1].strip() for t in transcripts
                }
            with open(l_path, "r") as f:
                label = f.read().split("\n")
                for l in label:
                    if str(l).startswith("["):
                        data = l[1:].split()
                        wav_folder = data[3][:-5]
                        wav_name = data[3] + ".wav"
                        emo = data[4]
                        wav_path = os.path.join(sess_autio_root, wav_folder, wav_name)
                        wav_data, _ = sf.read(wav_path, dtype="int16")
                        # Ignore samples with length < ignore_length
                        if len(wav_data) < ignore_length:
                            logging.warning(
                                f"Ignoring sample {wav_path} with length {len(wav_data)}"
                            )
                            continue
                        emo = iemocap2label.get(emo, None)
                        text_query = data[3] + " [{:08.4f}-{:08.4f}]".format(
                            float(data[0]), float(data[2][:-1])
                        )
                        if emo is not None:
                            text = transcripts.get(text_query, None)
                            if text is None:
                                text_query = data[3] + " [{:08.4f}-{:08.4f}]".format(
                                    float(data[0]), (float(data[2][:-1]) + 0.0001)
                                )
                                text = transcripts.get(text_query, None)
                                if text is None:
                                    text_query = data[
                                        3
                                    ] + " [{:08.4f}-{:08.4f}]".format(
                                        float(data[0]) + 0.0001, float(data[2][:-1])
                                    )
                                    text = transcripts.get(text_query, None)
                                    if text is None:
                                        print(transcripts.keys())
                                        print(text_query)
                                        raise Exception
                            samples.append((wav_path, text, emo))
                            labels.append(emo)

    # Shuffle and split
    temp = list(zip(samples, labels))
    random.Random(args.seed).shuffle(temp)
    samples, labels = zip(*temp)
    train, test_samples, train_labels, _ = train_test_split(
        samples, labels, test_size=0.1, random_state=args.seed
    )
    train_samples, val_samples, _, _ = train_test_split(
        train, train_labels, test_size=0.1, random_state=args.seed
    )
    # Save data
    os.makedirs(args.dataset + "_preprocessed", exist_ok=True)
    with open(os.path.join(args.dataset + "_preprocessed", "train.pkl"), "wb") as f:
        pickle.dump(train_samples, f)
    with open(os.path.join(args.dataset + "_preprocessed", "val.pkl"), "wb") as f:
        pickle.dump(val_samples, f)
    with open(os.path.join(args.dataset + "_preprocessed", "test.pkl"), "wb") as f:
        pickle.dump(test_samples, f)

    logging.info(f"Train samples: {len(train_samples)}")
    logging.info(f"Val samples: {len(val_samples)}")
    logging.info(f"Test samples: {len(test_samples)}")
    logging.info(f"Saved to {args.dataset + '_preprocessed'}")
    logging.info("Preprocessing finished successfully")


def preprocess_ESD(args):
    # ESD natively has 5 emotions (Angry/Happy/Neutral/Sad/Surprise).
    # Map directly to the project's label indices (ang=0, hap=1, sad=2,
    # neu=3, sur=4) so ESD is self-contained and does not depend on the
    # shared LABEL_MAP (which is still used by IEMOCAP/MELD).
    esd2label = {
        "Angry": 0,     # ang
        "Happy": 1,     # hap
        "Sad": 2,       # sad
        "Neutral": 3,   # neu
        "Surprise": 4,  # sur
    }

    directory = glob.glob(args.data_root + "/*")
    samples = []
    labels = []
    # Loop through all folders
    for dir in tqdm.tqdm(directory):
        # Read label file
        label_path = os.path.join(dir, os.path.basename(dir) + ".txt")
        with open(label_path, "r", encoding="utf-8") as f:
            label = f.read().strip().splitlines()
        # Extract samples from label file
        for l in label:
            filename, transcript, emotion = l.split("\t")
            target = esd2label.get(emotion, None)
            if target is not None:
                samples.append(
                    (
                        os.path.abspath(os.path.join(dir, emotion, filename + ".wav")),
                        transcript,
                        target,
                    )
                )
                # Labels are use for splitting
                labels.append(target)

    # Official ESD partition (Zhou et al., 2022): the 350 utterances of each
    # speaker-emotion pair are assigned by utterance id to a fixed evaluation
    # set (first 20), test set (next 30) and training set (remaining 300).
    # ESD file names encode a per-speaker global utterance id (Neutral 1-350,
    # Angry 351-700, Happy 701-1050, Sad 1051-1400, Surprise 1401-1750); the
    # offset within each 350-id emotion block determines the partition.
    train_samples, val_samples, test_samples = [], [], []
    for s in samples:
        m = re.search(r"(\d{4})_(\d+)\.wav", s[0])
        if m is None:
            raise ValueError("Cannot extract utterance id from path: {}".format(s[0]))
        offset = (int(m.group(2)) - 1) % 350  # 0-based position in the emotion block
        if offset < 20:
            val_samples.append(s)   # official evaluation set
        elif offset < 50:
            test_samples.append(s)  # official test set
        else:
            train_samples.append(s) # official training set

    # Save data
    os.makedirs(args.dataset + "_preprocessed", exist_ok=True)
    with open(os.path.join(args.dataset + "_preprocessed", "train.pkl"), "wb") as f:
        pickle.dump(train_samples, f)
    with open(os.path.join(args.dataset + "_preprocessed", "val.pkl"), "wb") as f:
        pickle.dump(val_samples, f)
    with open(os.path.join(args.dataset + "_preprocessed", "test.pkl"), "wb") as f:
        pickle.dump(test_samples, f)

    logging.info(f"Train samples: {len(train_samples)} (official ESD training set)")
    logging.info(f"Val samples: {len(val_samples)} (official ESD evaluation set)")
    logging.info(f"Test samples: {len(test_samples)} (official ESD test set)")
    logging.info(f"Saved to {args.dataset + '_preprocessed'}")
    logging.info("Preprocessing finished successfully")


def preprocess_MELD(args):
    meld2label = {
        "anger": "ang",
        "joy": "hap",
        "neutral": "neu",
        "sadness": "sad",
    }

    train_csv = os.path.join(args.data_root, "train_sent_emo.csv")
    val_csv = os.path.join(args.data_root, "dev_sent_emo.csv")
    test_csv = os.path.join(args.data_root, "test_sent_emo.csv")

    train_dataframe = pd.read_csv(train_csv)
    val_dataframe = pd.read_csv(val_csv)
    test_dataframe = pd.read_csv(test_csv)
    if args.all_classes:
        meld2label = {}
        dynamic_label_map = {}
        # Build the label set from the union of all splits so that an emotion
        # missing in one split (rare) is still mapped. Sorting gives a
        # deterministic, reproducible index assignment that matches the
        # official MELD alphabetical ordering:
        # anger=0, disgust=1, fear=2, joy=3, neutral=4, sadness=5, surprise=6
        labels = set()
        for df in (train_dataframe, val_dataframe, test_dataframe):
            labels.update(df["Emotion"].tolist())
        labels = sorted(labels)
        for i, label_name in enumerate(labels):
            meld2label[label_name] = i
        for i in range(len(labels)):
            dynamic_label_map[i] = i

        # Save labels
        os.makedirs(args.dataset + "_preprocessed", exist_ok=True)
        with open(os.path.join(args.dataset + "_preprocessed", "classes.json"), "w") as f:
            json.dump(meld2label, f)
        logging.info(f"All-classes mode: {len(labels)} classes -> {meld2label}")
        label_map = dynamic_label_map
    else:
        label_map = LABEL_MAP

    def _preprocess_data(data_path, dataframe):
        samples = []
        # Loop through all folders
        for _, row in tqdm.tqdm(dataframe.iterrows()):
            # Read label file
            label = meld2label.get(row.Emotion, None)
            if label is None:
                continue
            transcript = str(row.Utterance)
            video_path = os.path.abspath(
                os.path.join(
                    data_path, f"dia{row.Dialogue_ID}_utt{row.Utterance_ID}.mp4"
                )
            )
            audio_path = os.path.abspath(
                os.path.join(
                    data_path, f"dia{row.Dialogue_ID}_utt{row.Utterance_ID}.wav"
                )
            )
            # Reuse an existing .wav from a previous run when available; audio
            # extraction is deterministic, so we only (re)convert missing files.
            if os.path.exists(audio_path):
                samples.append((audio_path, transcript, label_map[label]))
                continue
            # Convert video to audio
            videoclip = None
            try:
                videoclip = VideoFileClip(video_path)
                videoclip.audio.write_audiofile(audio_path, verbose=False)
                samples.append((audio_path, transcript, label_map[label]))
            except Exception as e:
                # Do not drop the sample: fill with silent audio so the text
                # and label are retained for training/evaluation.
                logging.warning(
                    f"Can not preprocess video data: {video_path} - {e}; "
                    f"filling silent audio to keep the text sample."
                )
                try:
                    write_silent_wav(audio_path)
                    samples.append((audio_path, transcript, label_map[label]))
                except Exception as e2:
                    logging.warning(
                        f"Also failed to write silent audio: {audio_path} - {e2}"
                    )
            finally:
                if videoclip is not None:
                    try:
                        videoclip.close()
                    except Exception:
                        pass

        return samples

    train_samples = _preprocess_data(
        os.path.join(args.data_root, "train_splits"), train_dataframe
    )
    val_samples = _preprocess_data(
        os.path.join(args.data_root, "dev_splits_complete"), val_dataframe
    )
    test_samples = _preprocess_data(
        os.path.join(args.data_root, "output_repeated_splits_test"), test_dataframe
    )

    # Save data
    os.makedirs(args.dataset + "_preprocessed", exist_ok=True)
    with open(os.path.join(args.dataset + "_preprocessed", "train.pkl"), "wb") as f:
        pickle.dump(train_samples, f)
    with open(os.path.join(args.dataset + "_preprocessed", "val.pkl"), "wb") as f:
        pickle.dump(val_samples, f)
    with open(os.path.join(args.dataset + "_preprocessed", "test.pkl"), "wb") as f:
        pickle.dump(test_samples, f)

    logging.info(f"Train samples: {len(train_samples)}")
    logging.info(f"Train samples: {len(val_samples)}")
    logging.info(f"Test samples: {len(test_samples)}")
    logging.info(f"Saved to {args.dataset + '_preprocessed'}")
    logging.info("Preprocessing finished successfully")


def main(args):
    preprocess_fn = {
        "IEMOCAP": preprocess_IEMOCAP,
        "ESD": preprocess_ESD,
        "MELD": preprocess_MELD,
    }

    preprocess_fn[args.dataset](args)


def arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-ds", "--dataset", type=str, default="ESD", choices=["IEMOCAP", "ESD", "MELD"]
    )
    parser.add_argument(
        "-dr",
        "--data_root",
        type=str,
        default="./data/esd",
        help="Path to folder containing IEMOCAP data",
    )
    parser.add_argument("--all_classes", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--ignore_length",
        type=int,
        default=0,
        help="Ignore samples with length < ignore_length",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = arg_parser()
    main(args)
