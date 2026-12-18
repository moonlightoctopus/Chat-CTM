"""python evalout/live_und.py ckpt.pt : speak a fixed set of understanding prompts with the Piper voice (as a user would) and show the replies."""
import sys
sys.path.insert(0, ".")
import torch, online
torch.set_num_threads(6)
m, st = online.load(sys.argv[1], "data_toy.pt")
for q in ["Hi!", "The cup is red and the ball is blue. What color is the ball?", "The house is green and the tree is purple. What color is the house?",
          "Tom has a cat and Anna has a dog. Who has the dog?", "My name is Peter. What is my name?", "I like apples. What do I like?",
          "The sky is blue. Is the sky blue?", "The sky is blue. Is the sky red?", "Say elephant.", "What is three plus four?"]:
    mel = online.hear(q, st, "piper", "x", 0)
    print(f"you> {q}\nctm> {online.reply(m, mel)}", flush=True)
