"""Export the 300-exchange renderings data (data_p13r.pt) for the Rust binary brain: normalised mel frames + reply text + which rendering.
File format (little endian): u32 count; per item: u32 n_frames, f32 frames[n_frames*40], u8 tag (0..7), u16 reply_len, reply bytes."""
import struct, sys, torch
d = torch.load(sys.argv[1] if len(sys.argv) > 1 else "data_p13r.pt"); st = d["stats"]
out = open(sys.argv[2] if len(sys.argv) > 2 else "bitca/data.bin", "wb")
out.write(struct.pack("<I", len(d["mels"])))
for m, me in zip(d["mels"], d["meta"]):
    x = ((m.float() - st["mean"]) / st["std"]).contiguous()
    out.write(struct.pack("<I", x.shape[0])); out.write(x.numpy().astype("<f4").tobytes())
    r = me["reply"].encode("latin1")
    out.write(struct.pack("<BH", int(me["tag"][1:]), len(r))); out.write(r)
out.close(); print("exported", len(d["mels"]), "items")
