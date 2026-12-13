import sys
import atexit


class _Tee:
    """Mirror everything printed to stdout into a log file.
    The file name depends on MODEL, which is set later in the script, so output is
    buffered in memory until open() is called, then flushed to the file."""

    def __init__(self, stream):
        self.stream = stream
        self.buffer = []
        self.file = None

    def open(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.file.write("".join(self.buffer))
        self.buffer = []
        self.file.flush()

    def write(self, s):
        self.stream.write(s)
        if self.file:
            self.file.write(s)
            self.file.flush()
        else:
            self.buffer.append(s)

    def flush(self):
        self.stream.flush()
        if self.file:
            self.file.flush()

    def close(self):
        if self.file:
            self.file.close()
            self.file = None

    def __getattr__(self, name):
        return getattr(self.stream, name)


_tee = _Tee(sys.stdout)
sys.stdout = _tee
atexit.register(_tee.close)

import urllib.request
for u in ["https://archive.ics.uci.edu", "https://www.openml.org", "https://www.google.com"]:
    try:
        urllib.request.urlopen(u, timeout=10); print("OK  ", u)
    except Exception as e:
        print("FAIL", u, "->", e)

import os
from pathlib import Path
import pandas as pd

root = "/data"
data_file = os.path.join(root, "Skin_NonSkin.txt")

dataframe = pd.read_csv(data_file, sep=r'\s+', header=None, names=["B", "G", "R", "label"])
print(dataframe.head())

dataframe["label"] = dataframe["label"].map({1: "skin", 2: "non-skin"})

print(dataframe["label"].value_counts())

print(dataframe.columns)

print(dataframe.shape)

dataframe = dataframe.drop_duplicates()

print(dataframe.shape)

print(dataframe['label'].value_counts())

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix)

from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = ""
BATCH = 16

train_df, test_df = train_test_split(dataframe, test_size=0.3, stratify=dataframe.label, random_state=0)

test_all = test_df

stats = train_df.groupby("label")[["B", "G", "R"]].agg(["mean", "std", "median", "min", "max"]).round(1)

def class_text(y_val, letter):
    lines = [f"{letter}. {y_val} pixel"]
    
    for c, cname in [("B", "blue"), ("G", "green"), ("R", "red")]:
        s = stats.loc[y_val, c]
        lines.append(f" {cname}: mean={s['mean']}, std={s['std']}, median={s['median']}, min={s['min']}, max={s['max']}")
    
    return "\n".join(lines)

def make_system(skin_letter):
    other = "B" if skin_letter == "A" else "A"
    first, second = (("A", skin_letter == "A"), ("B", skin_letter == "B"))
    blocks = {skin_letter: class_text("skin", skin_letter), other: class_text("non-skin", other)}
    
    return ("You classify the color of a single image pixel as skin or non-skin.\n"
            "Colors are 8-bit values from 0 to 255. Below are the color statistics of "
            "reference pixels for each option.\n\n"
            + blocks["A"] + "\n\n" + blocks["B"]
            + "\n\nGiven a new pixel, answer with the letter of the most likely option "
              "(A or B) only.")
    
def make_user(row):
    return (f"Pixel color: blue={int(row.B)}, green={int(row.G)}, red={int(row.R)}\n"
            "Which option is this pixel? Answer A or B.")
    
print(make_system("A"))
print()
print(make_user(test_all.iloc[0]))

import warnings
warnings.filterwarnings("ignore")

MODEL = "Qwen/Qwen3-14B"

# start logging to UCI_SKIN_{model}.txt (everything printed so far is written first)
LOG_PATH = os.path.join(root, f"UCI_SKIN_{MODEL.replace('/', '_')}.txt")
_tee.open(LOG_PATH)
print("Logging to:", LOG_PATH)

tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")

if tok.pad_token is None:
    tok.pad_token = tok.eos_token
    
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto").eval()

ids_nospace = [tok.encode(l, add_special_tokens=False) for l in "AB"]
print("letter token ids: ", ids_nospace, tok.convert_ids_to_tokens(t[0] for t in ids_nospace))
assert all(len(t) == 1 for t in ids_nospace)
LETTER_IDS = [t[0] for t in ids_nospace]


def build(system, user):
    message = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    
    p = tok.apply_chat_template(message, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return p + "Answer: **"

from tqdm.auto import tqdm

@torch.no_grad()
def p_skin(rows_df, skin_letter, desc=None):
    system = make_system(skin_letter)
    recs = list(rows_df.itertuples())
    out = []
    for i in tqdm(range(0, len(recs), BATCH), desc=desc or f"skin={skin_letter}"):
        prompts = [build(system, make_user(r)) for r in recs[i:i + BATCH]]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
        two = torch.softmax(logits[:, LETTER_IDS].float(), dim=-1).cpu().numpy()
        out.append(two[:, 0] if skin_letter == "A" else two[:, 1])
        del enc, logits
        torch.cuda.empty_cache()
    return np.concatenate(out)

enc = tok(build(make_system("A"), make_user(test_all.iloc[0])), return_tensors="pt").to(model.device)
top = model(**enc).logits[0, -1].topk(5).indices
print("top-5 next tokens:", tok.convert_ids_to_tokens(top.tolist()))


def check(rows_df, skin_letter, n=5):
    system = make_system(skin_letter)
    recs = list(rows_df.itertuples())[:n]
    prompts = [build(system, make_user(r)) for r in recs]
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        pr = torch.softmax(model(**enc).logits[:, -1, :].float(), dim=-1)
    for r, row in zip(recs, pr):
        pa, pb = row[LETTER_IDS].tolist()
        print(f"true={'skin' if r.label else 'non-skin':8s} P(A)={pa:.3f} P(B)={pb:.3f} mass={pa+pb:.3f}")

check(test_all[test_all.label == "skin"], "A")
check(test_all[test_all.label == "non-skin"], "A")

p1 = p_skin(test_all, "A")
p2 = p_skin(test_all, "B")
p = (p1 + p2) / 2

y_true = (np.asarray(test_all.label) == "skin").astype(int)  

out = test_all[["B", "G", "R", "label"]].copy()
out["y_true"] = y_true
out["p_skin_orderA"] = p1
out["p_skin_orderB"] = p2
out["p_skin_avg"] = p
PRED_PATH = os.path.join(root, f"UCI_SKIN_{MODEL.replace('/', '_')}_predictions.csv")
out.to_csv(PRED_PATH, index=False)
print("Saved per-row predictions to:", PRED_PATH)

for name, pr in [("skin=A order", p1), ("skin=B order", p2), ("averaged", p)]:
    pred = (pr > 0.5).astype(int)
    print(f"{name:13s} acc={accuracy_score(y_true, pred):.3f} "
          f"bal_acc={balanced_accuracy_score(y_true, pred):.3f} "
          f"F1(skin)={f1_score(y_true, pred):.3f} "
          f"AUROC={roc_auc_score(y_true, pr):.3f}") 

print("confusion matrix (rows true non-skin/skin, cols pred):\n",
      confusion_matrix(y_true, (p > 0.5).astype(int)))

from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
for clf in [GaussianNB(), LogisticRegression(max_iter=1000)]:
    clf.fit(train_df[["B","G","R"]], train_df.label)
    print(type(clf).__name__, roc_auc_score(y_true, clf.predict_proba(test_all[["B","G","R"]])[:, 1]))

def logodds(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))

s = (logodds(p1) + logodds(p2)) / 2
print("AUROC log-odds avg:", roc_auc_score(y_true, s))
pred = (s > 0).astype(int)        # log-odds 0 == probability 0.5, no class-balance assumption
print("acc @ log-odds>0 threshold:", accuracy_score(y_true, pred))
print("bal_acc @ log-odds>0 threshold:", balanced_accuracy_score(y_true, pred))

s = (logodds(p1) + logodds(p2)) / 2          
print("1.7B log-odds avg AUROC:", roc_auc_score(y_true, s))
print("order agreement (corr):", np.corrcoef(p1, p2)[0, 1])