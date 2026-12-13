import atexit
import os
import sys


class _Tee:
    """Mirror console output to a log file, buffering until its path is known."""

    def __init__(self, stream):
        self.stream = stream
        self.buffer = []
        self.file = None

    def open(self, path, mode="w"):
        self.file = open(path, mode, encoding="utf-8")
        self.file.write("".join(self.buffer))
        self.buffer = []
        self.file.flush()

    def write(self, text):
        self.stream.write(text)
        if self.file:
            self.file.write(text)
            self.file.flush()
        else:
            self.buffer.append(text)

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


_stdout_tee = _Tee(sys.stdout)
_stderr_tee = _Tee(sys.stderr)
sys.stdout = _stdout_tee
sys.stderr = _stderr_tee
atexit.register(_stdout_tee.close)
atexit.register(_stderr_tee.close)

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForCausalLM


ROOT = "/data"
DATA_FILE = os.path.join(ROOT, "Skin_NonSkin.txt")
MODEL = "Qwen/Qwen3-14B"

N_ROWS = 200
THINK_BUDGET = 1024
ANSWER_TOKENS = 5
SKIN_FIRST = True
BATCH = 8
QUANTIZED = False
ANSWER_PREFIX = "Answer:"

MODEL_NAME = MODEL.replace("/", "_")
LOG_PATH = os.path.join(ROOT, f"UCI_SKIN_{MODEL_NAME}_generation_{THINK_BUDGET}_tokens.txt")
PRED_PATH = os.path.join(ROOT, f"UCI_SKIN_{MODEL_NAME}_generation_predictions_{THINK_BUDGET}_tokens.csv")
os.makedirs(ROOT, exist_ok=True)
_stdout_tee.open(LOG_PATH)
_stderr_tee.open(LOG_PATH, mode="a")
print("Logging to:", LOG_PATH)
print("Prediction CSV:", PRED_PATH)
print("Model:", MODEL)
print("Data file:", DATA_FILE)
print(
    f"Configuration: N_ROWS={N_ROWS}, THINK_BUDGET={THINK_BUDGET}, "
    f"ANSWER_TOKENS={ANSWER_TOKENS}, SKIN_FIRST={SKIN_FIRST}, "
    f"BATCH={BATCH}, QUANTIZED={QUANTIZED}"
)

df = pd.read_csv(DATA_FILE, sep=r"\s+", header=None, names=["B", "G", "R", "label"])
df["label"] = df["label"].map({1: "skin", 2: "non-skin"})
df = df.drop_duplicates()
train_df, test_df = train_test_split(
    df, test_size=0.3, stratify=df.label, random_state=0
)

test_rows = test_df.sample(N_ROWS, random_state=0)
y_true = (test_rows.label == "skin").to_numpy().astype(int)
rows = list(test_rows.itertuples())
print(
    f"test rows: {len(rows)}  skin: {y_true.sum()}  "
    f"non-skin: {len(y_true) - y_true.sum()}"
)

stats = (
    train_df.groupby("label")[["B", "G", "R"]]
    .agg(["mean", "std", "median", "min", "max"])
    .round(1)
)


def class_text(name):
    lines = [f"{name} pixel"]
    for column, color_name in [("B", "blue"), ("G", "green"), ("R", "red")]:
        values = stats.loc[name, column]
        lines.append(
            f" {color_name}: mean={values['mean']}, std={values['std']}, "
            f"median={values['median']}, min={values['min']}, max={values['max']}"
        )
    return "\n".join(lines)


blocks = [class_text("skin"), class_text("non-skin")]
if not SKIN_FIRST:
    blocks = blocks[::-1]

system_prompt = (
    "You classify the color of a single image pixel as skin or non-skin.\n"
    "Colors are 8-bit values from 0 to 255. Below are the color statistics of "
    "reference pixels for each class.\n\n"
    + "\n\n".join(blocks)
    + "\n\nGiven a new pixel, answer with 'skin' or 'non-skin' only."
)


def user_prompt(row):
    return (
        f"Pixel color: blue={int(row.B)}, green={int(row.G)}, red={int(row.R)}\n"
        "Is this pixel skin or non-skin? Answer 'skin' or 'non-skin' only."
    )


tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def build(row, thinking):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt(row)},
    ]
    prompt = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    return prompt if thinking else prompt + ANSWER_PREFIX


if not QUANTIZED:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()
else:
    from transformers import BitsAndBytesConfig

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        device_map="auto",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
        ),
    ).eval()

THINK_END_ID = tok.convert_tokens_to_ids("</think>")
print("</think> token id:", THINK_END_ID)


def parse_label(text):
    text = text.lower()
    if "non" in text:
        return 0
    if "skin" in text:
        return 1
    return -1


def report(name, predictions):
    unparsed = int((predictions == -1).sum())
    filled = np.where(predictions == -1, 1 - y_true, predictions)
    print(f"\n--- {name} ---")
    print("unparsed answers:", unparsed)
    print(
        "accuracy:",
        round(accuracy_score(y_true, filled), 3),
        "| majority-class baseline:",
        round(max(y_true.mean(), 1 - y_true.mean()), 3),
    )
    print(
        "balanced accuracy:",
        round(balanced_accuracy_score(y_true, filled), 3),
        "| F1(skin):",
        round(f1_score(y_true, filled, zero_division=0), 3),
    )
    print(
        "confusion matrix (rows true non-skin/skin, cols pred):\n",
        confusion_matrix(y_true, filled, labels=[0, 1]),
    )
    return filled


@torch.no_grad()
def generate(
    prompts, max_new_tokens, sample=False, stop_at_think_end=False, desc=None
):
    """Generate text in batches and record whether </think> was emitted."""
    texts = []
    closed = []
    for start in tqdm(range(0, len(prompts), BATCH), desc=desc):
        enc = tok(
            prompts[start : start + BATCH], return_tensors="pt", padding=True
        ).to(model.device)
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tok.pad_token_id,
        }
        if sample:
            generation_kwargs.update(
                do_sample=True, temperature=0.6, top_p=0.95, top_k=20
            )
        else:
            generation_kwargs.update(
                do_sample=False, temperature=None, top_p=None, top_k=None
            )
        if stop_at_think_end:
            generation_kwargs["eos_token_id"] = [THINK_END_ID, tok.eos_token_id]

        generated = model.generate(**enc, **generation_kwargs)[
            :, enc.input_ids.shape[1] :
        ]
        for generated_row in generated:
            token_ids = generated_row.tolist()
            closed.append(THINK_END_ID in token_ids)
            texts.append(tok.decode(token_ids, skip_special_tokens=True))
        del enc, generated
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return texts, np.array(closed)


prompts1 = [build(row, False) for row in rows]
text1, _ = generate(prompts1, ANSWER_TOKENS, desc="no thinking")
pred1 = np.array([parse_label(text) for text in text1])
print("first raw answers:", [text.strip() for text in text1[:8]])
filled1 = report("Ablation 1: no thinking", pred1)

torch.manual_seed(0)
prompts2 = [build(row, True) for row in rows]
think_out, closed = generate(
    prompts2,
    THINK_BUDGET,
    sample=True,
    stop_at_think_end=True,
    desc="thinking",
)
reasoning = [text.split("</think>")[0] for text in think_out]
truncated = ~closed
think_tokens = np.array(
    [len(tok.encode(text, add_special_tokens=False)) for text in reasoning]
)

prompts_answer = [
    prompt
    + text
    + ("" if text.endswith("\n") else "\n")
    + "</think>\n\n"
    for prompt, text in zip(prompts2, reasoning)
]
text2, _ = generate(prompts_answer, ANSWER_TOKENS, desc="answers")
pred2 = np.array([parse_label(text) for text in text2])

print("first raw answers:", [text.strip() for text in text2[:8]])
print(
    "thinking tokens: mean",
    round(think_tokens.mean(), 1),
    "median",
    int(np.median(think_tokens)),
    "max",
    int(think_tokens.max()),
)
print(
    f"cut off by the {THINK_BUDGET}-token budget: "
    f"{int(truncated.sum())}/{len(rows)}"
)
filled2 = report("Ablation 2: thinking", pred2)
print("\nexample reasoning (first row):\n", reasoning[0][:700])

print("rows where the two answers differ:", int((filled1 != filled2).sum()))
print(
    "no thinking correct, thinking wrong:",
    int(((filled1 == y_true) & (filled2 != y_true)).sum()),
)
print(
    "no thinking wrong, thinking correct:",
    int(((filled1 != y_true) & (filled2 == y_true)).sum()),
)

out = test_rows[["B", "G", "R", "label"]].copy()
out["y_true"] = y_true
out["text_nothink"] = [text.strip() for text in text1]
out["pred_nothink"] = pred1
out["text_think"] = [text.strip() for text in text2]
out["pred_think"] = pred2
out["think_tokens"] = think_tokens
out["think_truncated"] = truncated
out["reasoning"] = reasoning
out.to_csv(PRED_PATH, index=False)
print("Saved per-row generation results to:", PRED_PATH)
print(out.head())