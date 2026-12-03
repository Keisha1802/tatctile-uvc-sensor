"""TOUCH MEMORY: recognise OBJECTS (a valve, a bottle, a ball...) by how they felt before - like a person who
has held a valve before knows it again with closed eyes. Shape classes (sphere / cylinder / box) describe the
geometry; a real object (a valve: a round body + a stem + a handle) is a MIX of them, so it is recognised by its
whole touch signature compared with the signatures of earlier grasps of named objects.

Signature (averaged over the HOLD of one grasp; object_shape.ObjectShape.signature()):
  diameter (fingers + CAD), finger closure spread, and over the touching pads: mean / min / max curvature
  ratio k (dome 1, ridge 0), mean / max outline elongation, how many pads show an open line / a closed spot /
  a cut contact, imprint area and bend, plus the shape-class probabilities.
Teach: start servo_grasp with --object=NAME, grasp the object (a few times, different positions); every grasp
that reached HOLD adds its signature to grasp_logs/object_library.json.
Recognise: in HOLD the nearest stored signature (scaled distance) -> 'looks like NAME' when close enough."""
import json
import math
import os

import numpy as np

FEATS = ["diam", "spread", "k_mean", "k_min", "k_max", "asp_mean", "asp_max", "n_open", "n_closed", "n_cut",
         "area", "bend", "p_sphere", "p_cylinder", "p_box"]
SCALE = dict(diam=8.0, spread=10.0, k_mean=0.25, k_min=0.3, k_max=0.3, asp_mean=0.3, asp_max=0.35, n_open=1.0,
             n_closed=1.0, n_cut=1.2, area=0.08, bend=0.35, p_sphere=0.35, p_cylinder=0.35, p_box=0.35)
MATCH = 2.6            # scaled distance (~ RMS of 0.7 'noise units' per feature) below which it is the same object


def vec(sig):
    return np.array([float(sig.get(f, 0.0)) / SCALE[f] for f in FEATS])


class TouchLibrary:
    def __init__(self, path, log=print):
        self.path, self.log = path, log
        self.items = []                                  # [(name, sig dict)]
        try:
            d = json.load(open(path))
            self.items = [(it["name"], it["sig"]) for it in d.get("items", [])]
            if self.items:
                names = sorted({n for n, _ in self.items})
                self.log(f"[TOUCH] object memory: {len(self.items)} grasps of {len(names)} objects ({', '.join(names)})")
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def add(self, name, sig):
        if not name or not sig:
            return
        self.items.append((name, {k: round(float(v), 4) for k, v in sig.items()}))
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            json.dump(dict(feats=FEATS, items=[dict(name=n, sig=s) for n, s in self.items]),
                      open(self.path, "w"), indent=1)
        except OSError:
            pass
        n_ = sum(1 for n, _ in self.items if n == name)
        self.log(f"[TOUCH] remembered how '{name}' feels ({n_} grasp{'s' if n_ > 1 else ''} of it in the memory)")

    def match(self, sig):
        """-> (name, distance, margin to the next other object) or None"""
        if not self.items or not sig:
            return None
        v = vec(sig)
        best = {}
        for n, s in self.items:
            d = float(np.linalg.norm(v - vec(s)))
            best[n] = min(best.get(n, 1e9), d)
        order = sorted(best.items(), key=lambda kv: kv[1])
        name, d0 = order[0]
        d1 = order[1][1] if len(order) > 1 else math.inf
        return name, d0, d1 - d0
