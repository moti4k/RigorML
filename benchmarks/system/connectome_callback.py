"""Streaming two-seed GRU, exported for research. Only NumPy and the fitted tensors are needed."""
from collections import deque
from pathlib import Path

import numpy as np


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-80,80)))


class PredictionModel:
    def __init__(self):
        with np.load(Path(__file__).with_name("weights.npz"),allow_pickle=False) as archive:
            self.data = {k:archive[k] for k in archive.files}
        self.seq = None
        self.contrast = bool(self.data.pop("contrast"))

    def predict(self,data_point):
        x = np.asarray(data_point.state,dtype=np.float32)
        if data_point.seq_ix != self.seq or data_point.step_in_seq == 0:
            self.seq = data_point.seq_ix
            self.pos = 0
            self.h = np.zeros_like(self.data["gru.bias_hh_l0"][:,:96])
            if self.contrast:
                self.history = deque([x.copy()]*64,maxlen=64)
        if self.pos != data_point.step_in_seq or x.shape != (112,):
            raise ValueError("Invalid input shape or sequence order")
        self.pos += 1
        if self.contrast:
            self.history.append(x.copy())
            window = np.asarray(self.history)
            x = x+.25*(window[-4:].mean(0)-window.mean(0))
        w = self.data
        a = w["inp.0.weight"] @ x + w["inp.0.bias"]
        a *= sigmoid(a)
        i = (w["gru.weight_ih_l0"] @ a[:,:,None])[:,:,0] + w["gru.bias_ih_l0"]
        h = (w["gru.weight_hh_l0"] @ self.h[:,:,None])[:,:,0] + w["gru.bias_hh_l0"]
        r,z = np.split(sigmoid(i[:,:192]+h[:,:192]),2,axis=1)
        n = np.tanh(i[:,192:]+r*h[:,192:])
        self.h = (1-z)*n+z*self.h
        if not data_point.need_prediction:
            return None
        out = (w["head.weight"] @ self.h[:,:,None])[:,:,0] + w["head.bias"]
        return out.mean(0)
