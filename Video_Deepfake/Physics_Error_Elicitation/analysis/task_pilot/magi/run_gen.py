# Shim: diffusers 0.29.2 in env vg lacks diffusers.utils.load_video; provide one (list of PIL RGB frames).
import sys, runpy, cv2, PIL.Image, diffusers.utils as du
def load_video(path):
    c = cv2.VideoCapture(path); out = []
    while True:
        ok, f = c.read()
        if not ok: break
        out.append(PIL.Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    return out
du.load_video = load_video
sys.path.insert(0, ".")
sys.argv = ["generator_i2v_multinode.py"] + sys.argv[1:]
runpy.run_path("generator_i2v_multinode.py", run_name="__main__")
