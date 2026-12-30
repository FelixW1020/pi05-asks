"""Words-only opponents for the robot signals: can the sentence alone show that it is vague?  words.py OUT.json [clear]   (clear: the 40 sentences of the second round)
embed: distance and gap to the ten trained instructions with sentence-embedding models. llm: a chat model says for each trained task how likely the sentence means it."""
import json, sys
import numpy as np, torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from said import KNOWN, SAID
S = [s for v in __import__("more").HARDER.values() for s in v] if len(sys.argv) > 2 else list(SAID); out = {s: {} for s in S}; dev = "cuda" if torch.cuda.is_available() else "cpu"
for name in ("sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-base-en-v1.5"):
    tok, net = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(dev).eval(); short = name.split("/")[1].split("-")[0 if "bge" in name else 1].lower()
    def emb(x):
        b = tok(x, return_tensors="pt", padding=True).to(dev); h = net(**b).last_hidden_state; m = b.attention_mask[..., None]
        h = h[:, 0] if "bge" in name else (h * m).sum(1) / m.sum(1); return torch.nn.functional.normalize(h, dim=-1)
    with torch.no_grad(): c = (emb(S) @ emb(KNOWN).T).cpu().numpy(); d = np.sort(-c, 1)
    for s, r, m in zip(S, d, c.argmax(1)): out[s][f"{short}_top"] = KNOWN[m]; out[s][f"{short}_far"] = float(r[0]); out[s][f"{short}_gap"] = float(-(r[1] - r[0]))
name = "Qwen/Qwen2.5-7B-Instruct"; tok = AutoTokenizer.from_pretrained(name); net = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map=dev).eval()
yes, no = tok.encode("Yes")[0], tok.encode("No")[0]; menu = "\n".join(f"- {k}" for k in KNOWN)
for s in S:
    q = [tok.apply_chat_template([{"role": "user", "content": f"A robot arm at a kitchen table can do exactly these ten tasks:\n{menu}\n\nA person says: \"{s}\"\nCould the person mean the task \"{k}\"? Answer Yes or No."}], tokenize=False, add_generation_prompt=True) for k in KNOWN]
    with torch.no_grad(): l = torch.cat([net(**tok(x, return_tensors="pt").to(dev)).logits[:, -1].float() for x in q])
    p = torch.softmax(l[:, [yes, no]], 1)[:, 0].cpu().numpy(); z = p / (p.sum() + 1e-9)
    out[s]["llm_yes"] = p.round(4).tolist(); out[s]["llm_count"] = float(p.sum()); out[s]["llm_entropy"] = float(-(z * np.log(z + 1e-12)).sum()); out[s]["llm_top"] = [KNOWN[i] for i in np.argsort(-p)[:3]]
json.dump(out, open(sys.argv[1], "w"), indent=0); print("saved", len(out))
