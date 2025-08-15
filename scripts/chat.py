
# ----------------------------- Imports & Setup ---------------------------------
import os, argparse, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ----------------------------- Model Loading -----------------------------------
def load_model(base_id: str, adapter_dir: str):
   
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_id,
        quantization_config=bnb,
        device_map="auto",
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()

    head = model.get_output_embeddings()
    if head is not None and getattr(head, "weight", None) is not None:
        head.to(dtype=torch.bfloat16)

    torch.backends.cuda.matmul.allow_tf32 = True
    return tok, model

# ----------------------------- Context Management ------------------------------
def truncate_messages(tok, messages, max_context_tokens=1800):
    
    tmpl = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors=None)
    # Rough count by re-tokenizing (fast enough for a few turns)
    while True:
        ids = tok.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        n = ids.shape[-1]
        if n <= max_context_tokens or len(messages) <= 2:
            break
        # drop the oldest user+assistant pair (keep system)
        # messages[0] is system; remove messages[1:3]
        if len(messages) >= 3:
            del messages[1:3]
        else:
            break
    return messages

# ----------------------------- Generation --------------------------------------
def generate_reply(tok, model, messages, max_new_tokens=128):
   
    # Turn messages into a single prompt according to the model’s chat template
    input_ids = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(next(model.parameters()).device)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        temperature=1.2,    
        top_p=0.9,
        top_k=50,
        repetition_penalty=1.05,
        do_sample=True,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.eos_token_id,
    )

    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
        out = model.generate(input_ids, **gen_kwargs)

    text = tok.decode(out[0], skip_special_tokens=True)
    prompt_len = input_ids.shape[-1]
    reply = tok.decode(out[0][prompt_len:], skip_special_tokens=True).strip()
    return reply

# ----------------------------- Main Chat Loop ----------------------------------
def main():
    
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("MODEL_ID", "Qwen/Qwen2-7B-Instruct"))
    ap.add_argument("--adapter", required=True, help="Path to your LoRA adapter dir")
    ap.add_argument("--system", default="Bạn là Quân. Nhắn cho người yêu theo kiểu thân mật, hóm hỉnh, thỉnh thoảng code-switch VN/EN, dùng emoji vừa phải, ngắn gọn và ấm áp.")
    ap.add_argument("--max_ctx", type=int, default=1800)  # for a 7B in 4-bit, 1800 ctx + 128 gen is safe on 16GB
    args = ap.parse_args()

    tok, model = load_model(args.base, args.adapter)

    # Start chat history
    messages = [{"role": "system", "content": args.system}]

    print("Chat started. Type 'exit' to quit.\n")
    while True:
        user = input("You: ").strip()
        if user.lower() in {"exit", "quit"}:
            break
        messages.append({"role": "user", "content": user})

        # keep context under budget
        messages = truncate_messages(tok, messages, max_context_tokens=args.max_ctx)

        reply = generate_reply(tok, model, messages, max_new_tokens=128)
        print(f"Bot: {reply}\n")

        # add assistant turn to history
        messages.append({"role": "assistant", "content": reply})

# ----------------------------- Entry Point -------------------------------------
if __name__ == "__main__":
    main()
