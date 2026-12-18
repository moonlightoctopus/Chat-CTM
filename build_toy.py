import data_pipeline as dp
from toy_chat import toy_pairs

V = [dict(voice="Microsoft David Desktop", rate=0, tag="d0"),
     dict(voice="Microsoft David Desktop", rate=-2, tag="dslow"),
     dict(voice="Microsoft David Desktop", rate=2, tag="dfast"),
     dict(voice="Microsoft Zira Desktop", rate=0, tag="z0")]
dp.build(toy_pairs(), "data_toy.pt", "wav_toy", "sapi", V)
