# Running CTM on Kaggle

1. New notebook, Accelerator: GPU (T4), Internet: On. Upload this folder as a Dataset (or `git clone` it).
2. Cells:

```python
!apt-get install -y espeak-ng > /dev/null
%cd /kaggle/input/chatctm   # or wherever the code is; copy to /kaggle/working if you need write access
```
```python
# toy sanity check first (~2 min of TTS)
!python build_data.py --backend espeak --toy --out /kaggle/working/toy.pt --wavs /kaggle/working/wav
!python train_chat.py /kaggle/working/toy.pt --n 1024 --bs 32 --iters 2000 --ckpt --out /kaggle/working/ctm_toy.pt
```
```python
# real chat data: put a chat.jsonl ({"prompt","reply"} per line, short replies) in a Kaggle Dataset
!python build_data.py --backend espeak --pairs /kaggle/input/<your-dataset>/chat.jsonl --out /kaggle/working/chat.pt --wavs /kaggle/working/wav
!python train_chat.py /kaggle/working/chat.pt --n 2048 --bs 32 --iters 20000 --ckpt --out /kaggle/working/ctm_chat.pt
```

Notes
- `--ckpt` recomputes 64-step chunks in the backward pass so memory stays flat as sequences get longer.
- Sessions end after at most 12 h and the GPU quota is ~30 h/week: save checkpoints to /kaggle/working and download them.
- Piper (open-source neural TTS, more natural than espeak) is a drop-in upgrade for the `espeak` backend in
  `data_pipeline.synth`; it needs a voice model download, so I haven't wired it in yet.
