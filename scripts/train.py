# ----------------------------- Imports & Setup ---------------------------------
import os, torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
)
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig

# ----------------------------- Config ---------------------------------
MODEL_ID   = os.environ.get("MODEL_ID", "Qwen/Qwen2-7B-Instruct")
OUT_DIR    = os.environ.get("OUT_DIR", "./checkpoints/lora-quanbot")
TRAIN_FILE = os.environ.get("TRAIN_FILE", "./data/chat_tone.jsonl")
EVAL_FILE  = os.environ.get("EVAL_FILE",  "./data/eval_tone.jsonl")
# ----------------------- Tokenizer ------------------------------------
tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token 

# ----------------------- Data formatting ------------------------------
def to_text(ex):
    sys = ex.get("system","")
    inp = ex.get("input","")
    out = ex.get("output","")
    return {"text": f"<|system|>\n{sys}\n</s>\n<|user|>\n{inp}\n</s>\n<|assistant|>\n{out}"}

ds_train = load_dataset("json", data_files={"train": TRAIN_FILE})["train"].map(to_text)
ds_eval  = load_dataset("json", data_files={"eval":  EVAL_FILE })["eval"].map(to_text)

# ----------------------- Load base (4-bit bnb) ------------------------
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16, 
)


model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_cfg,
    device_map="auto",
)
model.config.use_cache = False
torch.backends.cuda.matmul.allow_tf32 = True

# ----------------------- LoRA config ----------------------------------

peft_cfg = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
)

# ----------------------- Training config (TRL SFTConfig) --------------
cfg = SFTConfig(
    output_dir=OUT_DIR,
    dataset_text_field="text",
    max_length=512,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,  
    learning_rate=2e-4,
    warmup_ratio=0.03,
    num_train_epochs=1,
    logging_strategy="steps",
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=200,
    save_total_limit=2,
    bf16=True,
    gradient_checkpointing=True,
    report_to="none",
)

# ----------------------- Trainer --------------------------------------
trainer = SFTTrainer(
    model=model,
    processing_class=tok,    
    train_dataset=ds_train,
    eval_dataset=ds_eval,
    peft_config=peft_cfg,
    args=cfg,
)
head = trainer.model.get_output_embeddings()
if head is not None and getattr(head, "weight", None) is not None:
    head.to(dtype=torch.bfloat16)

# ----------------------- Train & save ---------------------------------
trainer.train()
trainer.model.save_pretrained(OUT_DIR)  

# ----------------------- Quick smoke test -----------------------------
prompt = "<|system|>\nBạn nói chuyện như Quân, thân mật.\n</s>\n<|user|>\nTóm tắt email: Nhắc lịch 9am thứ Hai\n</s>\n<|assistant|>\n"
ids = tok(prompt, return_tensors="pt").to(next(trainer.model.parameters()).device)
model_for_gen = trainer.model.eval()
with torch.cuda.amp.autocast(dtype=torch.bfloat16):
    out = model_for_gen.generate(**ids, max_new_tokens=60)
print(tok.decode(out[0], skip_special_tokens=True))
