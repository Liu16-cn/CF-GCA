"""Re-extract MIUST features (emotion2vec + BERT word-level) for IEMOCAP.

The author's released `.npy` features are byte-truncated to 256 KB (their upload
mistake), so we re-extract from the raw IEMOCAP audio + transcripts that the
cf-gca pipeline already has. Produces the layout expected by `dataloader.py`:

    <out>/emotion2vec_iemocap/Session1..5/<Utterance_ID>.npy   (T, 768) float32
    <out>/bert_iemocap_wordlevel/Session1..5/<Utterance_ID>.npy (W, 768) float32
    <out>/iemocap_csv/Session1..5.csv     (Utterance_ID index + Emotion column)

Samples are read from the cf-gca IEMOCAP pkls (train/val/test pooled = 5,531
utterances). The session / utterance id are parsed from the wav path with the
same regexes as `src/utils/grouping.py`.

Dependencies:
    pip install funasr modelscope transformers torch

Usage (run on the server, from anywhere):
    python extract_features.py --pkl_root /path/to/cf-gca/scripts/IEMOCAP_preprocessed \
        --out /path/to/cf-gca/miust_baseline \
        --emotion2vec_model iic/emotion2vec_base_finetuned \
        --bert_model bert-base-uncased
"""

import argparse
import os
import pickle
import re
import sys
from collections import Counter

import numpy as np

# Our CF-GCA label mapping (ang=0, hap+exc=1, sad=2, neu=3) -> MIUST emotion string.
LABEL_TO_EMOTION = {0: "ang", 1: "hap", 2: "sad", 3: "neu"}

_SESSION_RE = re.compile(r"(Ses\d{2})")


def _cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def session_int_from_path(path: str) -> int:
    m = _SESSION_RE.search(str(path).replace("\\", "/"))
    if m is None:
        raise ValueError("cannot parse session from path: {}".format(path))
    return int(m.group(1)[-2:])


def utterance_id_from_path(path: str) -> str:
    name = os.path.basename(str(path).replace("\\", "/"))
    if name.endswith(".wav"):
        name = name[:-4]
    return name


def load_samples(pkl_root):
    """Pool train/val/test pkls into [(audio_path, text, label), ...]."""
    samples = []
    for name in ("train.pkl", "val.pkl", "test.pkl"):
        with open(os.path.join(pkl_root, name), "rb") as f:
            samples.extend(pickle.load(f))
    return samples


# ---------------------------------------------------------------------------
# emotion2vec
# ---------------------------------------------------------------------------
def build_emotion2vec(model_name):
    from funasr import AutoModel
    return AutoModel(model=model_name)


def extract_emotion2vec(model, wav_path):
    """Return frame-level (T, 768) float32 features for one utterance."""
    res = model.generate(input=wav_path, granularity="frame",
                         extract_embedding=True, output_dir=None)
    # funasr returns a list of dicts; each has 'feats' (numpy) and 'key'.
    feats = res[0]["feats"]
    feats = np.asarray(feats, dtype=np.float32)
    if feats.ndim == 1:
        feats = feats[None, :]
    return feats


# ---------------------------------------------------------------------------
# BERT word-level
# ---------------------------------------------------------------------------
def build_bert(model_name, device="cpu"):
    from transformers import BertTokenizer, BertModel
    tok = BertTokenizer.from_pretrained(model_name)
    bert = BertModel.from_pretrained(model_name)
    bert.to(device)
    bert.eval()
    return tok, bert


def _word_ids(tok, enc):
    """Per-token word index (None for special tokens), for fast OR slow tokenizers."""
    try:
        return enc.word_ids(batch_index=0)
    except (ValueError, AttributeError):
        pass
    # Slow tokenizer fallback: wordpiece tokens carry a '##' continuation prefix.
    tokens = tok.convert_ids_to_tokens(enc["input_ids"][0].tolist())
    word_ids = []
    wid = -1
    for t in tokens:
        if t.startswith("["):      # [CLS] / [SEP] / [PAD] / [UNK] / [MASK]
            word_ids.append(None)
        elif t.startswith("##"):   # wordpiece continuation of the current word
            word_ids.append(wid)
        else:                      # a new word begins
            wid += 1
            word_ids.append(wid)
    return word_ids


def extract_bert_words(tok, bert, text, device="cpu"):
    """Return (W, 768) word-level features (mean of subword embeddings)."""
    import torch
    enc = tok(text, return_tensors="pt", truncation=True, max_length=512)
    enc = {k: v.to(device) for k, v in enc.items()}
    word_ids = _word_ids(tok, enc)
    with torch.no_grad():
        out = bert(**enc).last_hidden_state[0]  # (T, 768)
    buckets = {}
    for t, wid in enumerate(word_ids):
        if wid is None:
            continue
        buckets.setdefault(wid, []).append(out[t])
    if not buckets:
        return np.zeros((1, 768), dtype=np.float32)
    vecs = [torch.stack(v).mean(0) for _, v in sorted(buckets.items())]
    return torch.stack(vecs).cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
def main(args):
    os.makedirs(args.out, exist_ok=True)
    audio_dir = os.path.join(args.out, "emotion2vec_iemocap")
    text_dir = os.path.join(args.out, "bert_iemocap_wordlevel")
    csv_dir = os.path.join(args.out, "iemocap_csv")
    os.makedirs(csv_dir, exist_ok=True)

    print("Loading samples from", args.pkl_root)
    samples = load_samples(args.pkl_root)
    if args.limit:
        samples = samples[: args.limit]
    print("total samples:", len(samples))

    print("Loading emotion2vec model:", args.emotion2vec_model)
    e2v = build_emotion2vec(args.emotion2vec_model)
    device = args.device or ("cuda" if _cuda_available() else "cpu")
    print("BERT device:", device)
    print("Loading BERT:", args.bert_model)
    tok, bert = build_bert(args.bert_model, device=device)

    # Group samples by session for CSV writing.
    rows_by_session = {}
    session_count = Counter()
    skipped = 0
    for i, (audio_path, text, label) in enumerate(samples):
        sess = session_int_from_path(audio_path)
        uid = utterance_id_from_path(audio_path)
        emotion = LABEL_TO_EMOTION.get(int(label), "neu")
        session_count[sess] += 1
        rows_by_session.setdefault(sess, []).append((uid, emotion))

        sess_dir_a = os.path.join(audio_dir, "Session{}".format(sess))
        sess_dir_t = os.path.join(text_dir, "Session{}".format(sess))
        af_path = os.path.join(sess_dir_a, uid + ".npy")
        tf_path = os.path.join(sess_dir_t, uid + ".npy")
        if os.path.exists(af_path) and os.path.exists(tf_path):
            skipped += 1
            continue
        os.makedirs(sess_dir_a, exist_ok=True)
        os.makedirs(sess_dir_t, exist_ok=True)

        try:
            af = extract_emotion2vec(e2v, audio_path)
            tf = extract_bert_words(tok, bert, text, device=device)
        except Exception as e:
            print("ERROR on {} ({})".format(uid, e))
            raise

        np.save(af_path, af)
        np.save(tf_path, tf)

        if (i + 1) % 200 == 0:
            print("  {}/{} done ({} skipped)".format(i + 1, len(samples), skipped))

    print("session counts:", dict(sorted(session_count.items())))

    # Write CSVs in the author's format (Utterance_ID index, Emotion column).
    for sess, rows in rows_by_session.items():
        path = os.path.join(csv_dir, "Session{}.csv".format(sess))
        with open(path, "w") as f:
            f.write("Utterance_ID,Emotion\n")
            for uid, emo in rows:
                f.write("{},{}\n".format(uid, emo))
    print("wrote CSVs to", csv_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pkl_root", required=True,
                   help="cf-gca IEMOCAP_preprocessed dir with train/val/test.pkl")
    p.add_argument("--out", default=".", help="output root (miust_baseline)")
    p.add_argument("--emotion2vec_model", default="iic/emotion2vec_base_finetuned")
    p.add_argument("--bert_model", default="bert-base-uncased")
    p.add_argument("--device", default="", help="cuda/cpu (default: auto)")
    p.add_argument("--limit", type=int, default=0, help="process first N samples (0=all)")
    main(p.parse_args())
