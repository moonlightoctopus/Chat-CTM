exec(open("evalout/add_listen.py", encoding="utf8").read().split('patch("pipes.py"')[0])
patch("pipes.py", [
('area=0, predict=0, recall=0, hear_at=None,', 'area=0, predict=0, recall=0, area_h=384, area_l=2, hear_at=None,'),
('hear_area.HearArea(C * G * G, n_mel, predict=bool(predict))', 'hear_area.HearArea(C * G * G, n_mel, h=area_h, layers=area_l, predict=bool(predict))')])
patch("stream.py", [
('recall=cfg.get("pipe_recall", 0), ', 'recall=cfg.get("pipe_recall", 0), area_h=cfg.get("pipe_area_h", 384), area_l=cfg.get("pipe_area_l", 2), '),
('pipe_recall=int(a.recall_mem), ', 'pipe_recall=int(a.recall_mem), pipe_area_h=a.area_h, pipe_area_l=a.area_l, '),
('ap.add_argument("--recall", default=None,', 'ap.add_argument("--area_h", type=int, default=384, help="hearing area: width of its recurrent layers"); ap.add_argument("--area_l", type=int, default=2, help="hearing area: number of recurrent layers"); ap.add_argument("--recall", default=None,')])
