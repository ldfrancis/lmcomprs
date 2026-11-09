from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "Qwen/Qwen3-0.6B"

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
)


def tokens_for_bytes(tokenizer):
    vocab = tokenizer.get_vocab()
    # GPT-2's standard byte -> unicode-char mapping used by byte-level BPE
    bs = list(range(ord('!'), ord('~')+1)) + list(range(0xA1, 0xAC+1)) + list(range(0xAE, 0xFF+1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    byte_map = dict(zip(bs, map(chr, cs)))
    return torch.tensor(
        [vocab[byte_map[b]] for b in range(256)]
    )

inputs = tokenizer("how are you", return_tensors="pt")
byte_tokens = tokens_for_bytes(tokenizer)

# sample from the model: sample n next byte tokens from the model
with torch.no_grad():
    context = inputs["input_ids"]
    n = 50  # number of next byte tokens to sample
    for _ in range(n):
        logits = model(input_ids=context, attention_mask=torch.ones_like(context)).logits
        probs = torch.softmax(logits[:, -1, :], dim=-1)
        sampled_token = torch.multinomial(probs, num_samples=1)  # [1, 1], byte value 0-255
        # sampled_token = byte_tokens[sampled_byte]  # map back to the original byte token, still [1, 1]
        context = torch.cat([context, sampled_token], dim=1)
        # repr() makes whitespace like "\n" visible; a lone byte >= 0x80 decodes to "\ufffd"
    print("Full text:", repr(tokenizer.decode(context[0])))

breakpoint()
