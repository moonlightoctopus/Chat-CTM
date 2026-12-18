"""The cue words of the PICKING exercise ("last <sentence>" / "number <sentence>"), 3 Piper renderings each -> data_cue.pt.   python build_cue.py"""
import data_pipeline as dp
V = [dict(voice=f"piper:{n}", rate=r, tag=f"w{i}") for i, (n, r) in enumerate([(0.5, 0.0), (0.7, 1.0), (0.9, -1.0)])]
dp.build([("last", "last"), ("number", "number")], "data_cue.pt", "wav_cue", "piper", V)
