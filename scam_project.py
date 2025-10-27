import subprocess
import sys
import os
import re
import numpy as np
def install_packages():
    packages = ["datasets", "evaluate", "transformers[sentencepiece]", "accelerate", "torch"]
    for package in packages:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
try:
    from datasets import load_dataset, DatasetDict
    from transformers import BertTokenizerFast, AutoModelForSequenceClassification, AutoTokenizer, pipeline, DataCollatorWithPadding
    from accelerate import Accelerator
    import evaluate
    import torch
    from torch.utils.data import DataLoader
    from torch.optim import AdamW
    from transformers import get_scheduler
    from tqdm.auto import tqdm
except ImportError:
    install_packages()
    from datasets import load_dataset, DatasetDict
    from transformers import BertTokenizerFast, AutoModelForSequenceClassification, AutoTokenizer, pipeline, DataCollatorWithPadding
    from accelerate import Accelerator
    import evaluate
    import torch
    from torch.utils.data import DataLoader
    from torch.optim import AdamW
    from transformers import get_scheduler
    from tqdm.auto import tqdm

label2id = {"normal": 0, "scam": 1}
id2label = {v: k for k, v in label2id.items()}

DATA_PATH = os.path.join(os.path.dirname(__file__), "1000000.csv")
fraud = load_dataset("csv", data_files=DATA_PATH)
fraud["train"] = fraud["train"].shuffle(seed=5566)
test_split = fraud["train"].train_test_split(test_size=0.3, seed=42)
valid_split = test_split["test"].train_test_split(test_size=0.5, seed=42)
dataset_dict = DatasetDict({
    "train": test_split["train"],
    "test": valid_split["train"],
    "valid": valid_split["test"]
})

def normalize_domain(domain):
    domain = domain.lower()
    domain = domain.replace("www.", "")
    domain = re.sub(r"^m\.", "", domain)
    return domain
def process_url(text):
    url_pattern = r"https?://([\w.-]+)(/[\w./?=&%-]*)?"
    def repl(match):
        domain = normalize_domain(match.group(1))
        return f"<URL_{domain}>"
    return re.sub(url_pattern, repl, text)
def process_order(text):
    return re.sub(r"[A-Z]\d{6}", "<ORDER>", text)
def process_money(text):
    return re.sub(r"NT\$[\d,]+", "<MONEY>", text)
def process_phone(text):
    return re.sub(r"\d{4}-\d{3,4}-\d{3,4}", "<PHONE>", text)
def preprocess_text(text):
    text = process_url(text)
    text = process_order(text)
    text = process_money(text)
    text = process_phone(text)
    return text

special_tokens = [
    "<URL_momoshop.com.tw>",
    "<URL_secure-tw.shop>",
    "<URL_tw-verify.co>",
    "<URL_check-bonus.net>",
    "<URL_bot.com.tw>",
    "<ORDER>",
    "<MONEY>",
    "<PHONE>"
]

checkpoint = "bert-base-chinese"
tokenizer = BertTokenizerFast.from_pretrained(checkpoint)
checkpoint = "ckiplab/bert-base-chinese"
model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)
tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
model.resize_token_embeddings(len(tokenizer))

def preprocess_function(data):
    texts = [str(preprocess_text(t)) for t in data["message"]]
    data["labels"] = [label2id[l] for l in data["label"]]
    tokenized = tokenizer(
        texts,
        truncation=True,
    )
    tokenized["labels"] = data["labels"]
    return tokenized

encoded_dataset = dataset_dict.map(preprocess_function, batched=True)
data_collator = DataCollatorWithPadding(tokenizer)
encoded_dataset = encoded_dataset.remove_columns(["message", "label"])
encoded_dataset.set_format("torch")
train_dataloader = DataLoader(
    encoded_dataset["train"], shuffle=True, batch_size=8, collate_fn=data_collator
)
eval_dataloader = DataLoader(
    encoded_dataset["valid"], batch_size=8, collate_fn=data_collator
)

def training_function():
    accelerator = Accelerator()
    optimizer = AdamW(model.parameters(), lr=3e-5)
    train_dl, eval_dl, train_model, optimizer = accelerator.prepare(
        train_dataloader, eval_dataloader, model, optimizer
    )
    num_epochs = 3
    num_training_steps = num_epochs * len(train_dl)
    lr_scheduler = get_scheduler(
        "linear", optimizer=optimizer, num_warmup_steps=100, num_training_steps=num_training_steps
    )
    progress_bar = tqdm(range(num_training_steps))
    for epoch in range(num_epochs):
        train_model.train()
        for batch in train_dl:
            outputs = train_model(**batch)
            loss = outputs.loss
            accelerator.backward(loss)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            progress_bar.update(1)
        train_model.eval()
        accuracy_metric = evaluate.load("accuracy")
        f1_metric = evaluate.load("f1")
        for batch in eval_dl:
            with torch.no_grad():
                outputs = train_model(**batch)
            preds = outputs.logits.argmax(dim=-1)
            preds, labels = accelerator.gather_for_metrics((preds, batch["labels"]))
            accuracy_metric.add_batch(predictions=preds, references=labels)
            f1_metric.add_batch(predictions=preds, references=labels)
        if accelerator.is_main_process:
            acc = accuracy_metric.compute()
            f1 = f1_metric.compute(average="weighted")
            accelerator.print(f"Epoch {epoch+1}: Accuracy={acc['accuracy']:.4f}, F1={f1['f1']:.4f}")
    accelerator.end_training()
    save_path = os.path.join(os.path.dirname(__file__), "my_trained_model")
    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(train_model)
    unwrapped_model.save_pretrained(
        save_path,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save
    )
    tokenizer.save_pretrained(save_path)
    print(f"Model and tokenizer saved to {save_path}")

if __name__ == "__main__":
    training_function()
    # 測試與推論
    accelerator = Accelerator(device_placement=True)
    model_path = os.path.join(os.path.dirname(__file__), "my_trained_model")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    test_dataloader = DataLoader(
        encoded_dataset["test"],
        batch_size=8,
        collate_fn=data_collator
    )
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")
    model.eval()
    for batch in test_dataloader:
        with torch.no_grad():
            outputs = model(**batch)
        preds = outputs.logits.argmax(dim=-1)
        preds, labels = accelerator.gather_for_metrics((preds, batch["labels"]))
        accuracy_metric.add_batch(predictions=preds, references=labels)
        f1_metric.add_batch(predictions=preds, references=labels)
    if accelerator.is_main_process:
        acc = accuracy_metric.compute()
        f1 = f1_metric.compute(average="weighted")
        accelerator.print(f"Test Accuracy: {acc['accuracy']:.4f}, Test F1: {f1['f1']:.4f}")
    import glob
    print("模型目錄內容：", glob.glob(os.path.join(model_path, "*")))
    classification = pipeline("text-classification", model=model, tokenizer=tokenizer)
    id2label_map = {"LABEL_0": "normal", "LABEL_1": "scam"}
    while True:
        user_input = input("請輸入一則訊息 (exit 離開): ")
        if user_input.lower() == "exit":
            break
        pred = classification(user_input, truncation=True, max_length=128)[0]
        label = pred['label']
        score = pred['score']
        label_type = id2label_map.get(label, label)
        print(f"\n🕵️ 模型預測結果：{label_type}")
        print(f"📊 置信分數：{score:.4f}")
        if label_type == "scam":
            print("⚠️ 這則訊息可能是詐騙！")
        else:
            print("✅ 看起來是正常訊息。")
    print("使用者離開")

print(fraud_valid)
print(fraud_test)
print(fraud_train)

# 載入tokenizer
from transformers import BertTokenizerFast

# 分詞器檢查點使用google bert-base-chinese
checkpoint = "bert-base-chinese"
tokenizer = BertTokenizerFast.from_pretrained(checkpoint)

from transformers import AutoModelForSequenceClassification

# 使用繁體中文的bert預訓練模型
checkpoint = "ckiplab/bert-base-chinese"
model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)

# 把標籤轉成數字讓模型辨認
import subprocess
import sys
def install_packages():
    packages = ["datasets", "evaluate", "transformers[sentencepiece]"]
    for package in packages:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
try:
    from datasets import load_dataset
    from transformers import BertTokenizerFast, AutoModelForSequenceClassification, AutoTokenizer, pipeline, DataCollatorWithPadding
    from accelerate import Accelerator
    import evaluate
    import torch
    from torch.utils.data import DataLoader
except ImportError:
    install_packages()
    from datasets import load_dataset
    from transformers import BertTokenizerFast, AutoModelForSequenceClassification, AutoTokenizer, pipeline, DataCollatorWithPadding
    from accelerate import Accelerator
    import evaluate
    import torch
    from torch.utils.data import DataLoader
# 模型輸出數字轉字串
import os
DATA_PATH = os.path.join(os.path.dirname(__file__), "1000000.csv")
fraud = load_dataset("csv", data_files=DATA_PATH)
from datasets import DatasetDict

dataset_dict = DatasetDict({
  "train" : test_split["train"],
  "test" : valid_split["train"],
  "valid" : valid_split["test"]
})
dataset_dict

import re

def normalize_domain(domain):
    domain = domain.lower()
    domain = domain.replace("www.", "")
    domain = re.sub(r"^m\.", "", domain)
    return domain

def process_url(text):
    url_pattern = r"https?://([\w.-]+)(/[\w./?=&%-]*)?"
    def repl(match):
        domain = normalize_domain(match.group(1))
        return f"<URL_{domain}>"
    return re.sub(url_pattern, repl, text)

def process_order(text):
    return re.sub(r"[A-Z]\d{6}", "<ORDER>", text)

def process_money(text):
    return re.sub(r"NT\$[\d,]+", "<MONEY>", text)

def process_phone(text):
    return re.sub(r"\d{4}-\d{3,4}-\d{3,4}", "<PHONE>", text)

def preprocess_text(text):
    text = process_url(text)
    text = process_order(text)
    text = process_money(text)
    text = process_phone(text)
    return text

special_tokens = [
    "<URL_momoshop.com.tw>",
    "<URL_secure-tw.shop>",
    "<URL_tw-verify.co>",
    "<URL_check-bonus.net>",
    "<URL_bot.com.tw>",
    "<ORDER>",
    "<MONEY>",
    "<PHONE>"
]

# 加入資料網址、金額、單號處理過的特殊token
tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
# 詞嵌入層（embedding layer）擴充到新的 tokenizer 大小
model.resize_token_embeddings(len(tokenizer))

# 把資料作前處理轉換成tokenize
def preprocess_function(data):
    texts = [str(preprocess_text(t)) for t in data["message"]]
    data["labels"] = [label2id[l] for l in data["label"]]

    tokenized = tokenizer(
        texts,
        truncation=True,
    )
    tokenized["labels"] = data["labels"]
    return tokenized

encoded_dataset = dataset_dict.map(preprocess_function, batched = True)
encoded_dataset

sample = encoded_dataset["train"]["input_ids"][6]
decoded = tokenizer.decode(sample)
decoded

from transformers import DataCollatorWithPadding

data_collator = DataCollatorWithPadding(tokenizer)
encoded_dataset = encoded_dataset.remove_columns(["message", "label"])
encoded_dataset.set_format("torch")
encoded_dataset["train"][0]

import numpy as np
np.unique(encoded_dataset["train"]["labels"], return_counts=True)

from torch.utils.data import DataLoader

# 載入dataloader來迭代資料
train_dataloader = DataLoader(
    encoded_dataset["train"], shuffle=True, batch_size=8, collate_fn=data_collator
)

eval_dataloader = DataLoader(
    encoded_dataset["valid"], batch_size=8, collate_fn=data_collator
)

from accelerate import Accelerator
from torch.optim import AdamW
from transformers import get_scheduler
from tqdm.auto import tqdm
import torch
import evaluate


# 定義手動訓練函式
def training_function():
    accelerator = Accelerator()
    optimizer = AdamW(model.parameters(), lr=3e-5)

    # 包裝 dataloader + 模型 + optimizer
    train_dl, eval_dl, train_model, optimizer = accelerator.prepare(
        train_dataloader, eval_dataloader, model, optimizer
    )

    num_epochs = 3
    num_training_steps = num_epochs * len(train_dl)
    lr_scheduler = get_scheduler(
        "linear", optimizer=optimizer, num_warmup_steps=100, num_training_steps=num_training_steps
    )

    progress_bar = tqdm(range(num_training_steps))

    for epoch in range(num_epochs):
        # 訓練
        train_model.train()
        for batch in train_dl:
            outputs = train_model(**batch)
            loss = outputs.loss
            accelerator.backward(loss)

            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            progress_bar.update(1)

        # 評估
        train_model.eval()
        # 載入評估指標
        accuracy_metric = evaluate.load("accuracy")
        f1_metric = evaluate.load("f1")
        for batch in eval_dl:
            with torch.no_grad():
                outputs = train_model(**batch)
            preds = outputs.logits.argmax(dim=-1)
            preds, labels = accelerator.gather_for_metrics((preds, batch["labels"]))
            accuracy_metric.add_batch(predictions=preds, references=labels)
            f1_metric.add_batch(predictions=preds, references=labels)

        # 計算並輸出評估指標
        if accelerator.is_main_process:
            acc = accuracy_metric.compute()
            f1 = f1_metric.compute(average="weighted")
            accelerator.print(f"Epoch {epoch+1}: Accuracy={acc['accuracy']:.4f}, F1={f1['f1']:.4f}")

    # 結束訓練
    accelerator.end_training()


    # 訓練完成後保存模型和tokenizer
    save_path = os.path.join(os.path.dirname(__file__), "my_trained_model")
    accelerator.wait_for_everyone()  # 確保多 GPU 訓練同步完成
    unwrapped_model = accelerator.unwrap_model(train_model)  # 取得原始模型
    unwrapped_model.save_pretrained(
        save_path,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save
    )
    tokenizer.save_pretrained(save_path)
    print(f"Model and tokenizer saved to {save_path}")

from accelerate import notebook_launcher

if __name__ == "__main__":
    training_function()
    # 測試與推論流程
    accelerator = Accelerator(device_placement=True)
    model_path = os.path.join(os.path.dirname(__file__), "my_trained_model")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    test_dataloader = DataLoader(
        encoded_dataset["test"],
        batch_size=8,
        collate_fn=data_collator
    )
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")
    model.eval()
    for batch in test_dataloader:
        with torch.no_grad():
            outputs = model(**batch)
        preds = outputs.logits.argmax(dim=-1)
        preds, labels = accelerator.gather_for_metrics((preds, batch["labels"]))
        accuracy_metric.add_batch(predictions=preds, references=labels)
        f1_metric.add_batch(predictions=preds, references=labels)
    if accelerator.is_main_process:
        acc = accuracy_metric.compute()
        f1 = f1_metric.compute(average="weighted")
        accelerator.print(f"Test Accuracy: {acc['accuracy']:.4f}, Test F1: {f1['f1']:.4f}")
    import glob
    print("模型目錄內容：", glob.glob(os.path.join(model_path, "*")))
    classification = pipeline("text-classification", model=model, tokenizer=tokenizer)
    id2label_map = {"LABEL_0": "normal", "LABEL_1": "scam"}
    while True:
        user_input = input("請輸入一則訊息 (exit 離開): ")
        if user_input.lower() == "exit":
            break
        pred = classification(user_input, truncation=True, max_length=128)[0]
        label = pred['label']
        score = pred['score']
        label_type = id2label_map.get(label, label)
        print(f"\n🕵️ 模型預測結果：{label_type}")
        print(f"📊 置信分數：{score:.4f}")
        if label_type == "scam":
            print("⚠️ 這則訊息可能是詐騙！")
        else:
            print("✅ 看起來是正常訊息。")
    print("使用者離開")

