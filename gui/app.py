# -*- coding: utf-8 -*-
"""
Графічний інтерфейс (Tkinter) для виявлення військової техніки на аеросвітлинах.

Запуск з кореня проєкту:  python gui/app.py
"""
import csv
import os
import sys
import threading
import tkinter as tk
from collections import Counter
from tkinter import filedialog, messagebox, ttk

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageTk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLASSES_UA  # noqa: E402
from models.detector import build_model  # noqa: E402
from utils.infer import predict  # noqa: E402

COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#ffe119"]
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
BASE_THR = 0.55                       # типовий поріг для всіх класів
DEFAULT_THR = {"Танк": 0.45}          # винятки: клас -> типовий поріг


def default_thr(i):
    return DEFAULT_THR.get(CLASSES_UA[i], BASE_THR)


def get_font(size):
    """Шрифт з підтримкою кирилиці (Windows / Linux), інакше — стандартний."""
    for f in ("arial.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_dets(img, dets):
    """Малює рамки та підписи «клас впевненість» на копії PIL-зображення."""
    im = img.copy()
    dr = ImageDraw.Draw(im)
    lw = max(2, round(max(im.size) / 400))
    font = get_font(max(12, round(max(im.size) / 60)))
    for x1, y1, x2, y2, s, c in dets.tolist():
        col = COLORS[int(c) % len(COLORS)]
        dr.rectangle([x1, y1, x2, y2], outline=col, width=lw)
        txt = f"{CLASSES_UA[int(c)]} {s:.2f}"
        tb = dr.textbbox((x1, y1), txt, font=font)
        ty = y1 - (tb[3] - tb[1]) - 4 if y1 > (tb[3] - tb[1]) + 4 else y2 + 2
        dr.rectangle([x1, ty, x1 + tb[2] - tb[0] + 6, ty + tb[3] - tb[1] + 4], fill=col)
        dr.text((x1 + 3, ty + 1), txt, fill="white", font=font)
    return im


def filter_dets(dets, thr_list):
    """Залишає детекції, у яких впевненість >= порогу свого класу (thr_list[клас])."""
    thr = torch.tensor(thr_list, dtype=dets.dtype).to(dets.device)
    return dets[dets[:, 4] >= thr[dets[:, 5].long()]]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Виявлення військової техніки на аеросвітлинах")
        self.geometry("1200x760")
        self.model, self.imgsz, self.img, self.result, self.dets = None, 640, None, None, None
        self.img_path = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.thr_win = None
        # пороги за класами (змінні) та їхні підписи
        self.thr = [tk.DoubleVar(value=default_thr(i)) for i in range(len(CLASSES_UA))]
        self.thr_txt = [tk.StringVar(value=f"{v.get():.2f}") for v in self.thr]
        for i, v in enumerate(self.thr):
            v.trace_add("write", lambda *a, i=i: self.thr_txt[i].set(f"{self.thr[i].get():.2f}"))
        self._build()
        default = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "run", "best.pt")
        if os.path.exists(default):
            self.load_weights(default)

    # ------------------------------------------------------------ розмітка вікна
    def _build(self):
        side = ttk.Frame(self, padding=8)
        side.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Button(side, text="Файл ваг (.pt)…", command=self.choose_weights).pack(fill=tk.X, pady=2)
        self.w_lbl = ttk.Label(side, text="Ваги не завантажено", wraplength=230, foreground="#a00")
        self.w_lbl.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(side, text="Відкрити зображення…", command=self.open_image).pack(fill=tk.X, pady=2)

        ttk.Label(side, text="Загальний поріг (усі класи):").pack(anchor="w", pady=(10, 0))
        self.conf = tk.DoubleVar(value=BASE_THR)
        self.conf_lbl = ttk.Label(side, text=f"{BASE_THR:.2f}")
        ttk.Scale(side, from_=0.05, to=0.95, variable=self.conf,
                  command=lambda v: self.on_global(float(v))).pack(fill=tk.X)
        self.conf_lbl.pack(anchor="e")
        ttk.Button(side, text="Пороги за класами…", command=self.open_thresholds).pack(fill=tk.X, pady=2)

        self.tiling = tk.StringVar(value="auto")
        ttk.Label(side, text="Розбиття на плитки:").pack(anchor="w", pady=(6, 0))
        for t, v in (("Автоматично", "auto"), ("Увімкнено", "on"), ("Вимкнено", "off")):
            ttk.Radiobutton(side, text=t, value=v, variable=self.tiling).pack(anchor="w")

        ttk.Button(side, text="Виявити", command=self.detect).pack(fill=tk.X, pady=(12, 2))
        ttk.Button(side, text="Зберегти результат…", command=self.save).pack(fill=tk.X, pady=2)
        ttk.Button(side, text="Обробити папку…", command=self.process_folder).pack(fill=tk.X, pady=2)

        ttk.Label(side, text="Знайдено об'єктів:").pack(anchor="w", pady=(14, 2))
        self.tree = ttk.Treeview(side, columns=("n",), height=8)
        self.tree.heading("#0", text="Клас"); self.tree.heading("n", text="К-сть")
        self.tree.column("#0", width=150); self.tree.column("n", width=60, anchor="center")
        self.tree.pack(fill=tk.X)
        self.status = ttk.Label(side, text="", wraplength=230)
        self.status.pack(fill=tk.X, pady=8)
        self.progress = ttk.Progressbar(side, mode="determinate")
        self.progress.pack(fill=tk.X)

        self.canvas = tk.Canvas(self, bg="#202020", highlightthickness=0)
        self.canvas.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda e: self.show())

    # ------------------------------------------------------------ пороги
    def thresholds(self):
        return [v.get() for v in self.thr]

    def on_global(self, v):
        """Загальний повзунок виставляє однаковий поріг для всіх класів."""
        self.conf_lbl.config(text=f"{v:.2f}")
        for var in self.thr:
            var.set(v)
        self.refresh()

    def reset_thr(self):
        self.conf.set(BASE_THR)
        self.conf_lbl.config(text=f"{BASE_THR:.2f}")
        for i, var in enumerate(self.thr):
            var.set(default_thr(i))
        self.refresh()

    def open_thresholds(self):
        if self.thr_win is not None and self.thr_win.winfo_exists():
            self.thr_win.lift()
            return
        w = tk.Toplevel(self)
        w.title("Пороги за класами")
        w.resizable(False, False)
        self.thr_win = w
        f = ttk.Frame(w, padding=12)
        f.pack()
        for i, name in enumerate(CLASSES_UA):
            ttk.Label(f, text=name, width=16).grid(row=i, column=0, sticky="w", pady=4)
            ttk.Scale(f, from_=0.05, to=0.95, variable=self.thr[i], length=220,
                      command=lambda v: self.refresh()).grid(row=i, column=1, padx=8)
            ttk.Label(f, textvariable=self.thr_txt[i], width=5).grid(row=i, column=2)
        ttk.Button(f, text="Скинути до типових", command=self.reset_thr).grid(
            row=len(CLASSES_UA), column=0, columnspan=3, sticky="ew", pady=(10, 0))

    # ------------------------------------------------------------ дії
    def choose_weights(self):
        p = filedialog.askopenfilename(filetypes=[("PyTorch weights", "*.pt"), ("Усі файли", "*.*")])
        if p:
            self.load_weights(p)

    def load_weights(self, path):
        try:
            ck = torch.load(path, map_location=self.device, weights_only=False)
            m = build_model(len(ck["classes"]), ck["size"])
            m.load_state_dict(ck.get("model") if "ema" not in ck else ck["ema"])
            self.model, self.imgsz = m.to(self.device).eval(), ck["imgsz"]
            self.w_lbl.config(text=f"{os.path.basename(path)} (imgsz {self.imgsz}, {self.device})", foreground="#070")
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Помилка", f"Не вдалося завантажити ваги:\n{e}")

    def open_image(self):
        p = filedialog.askopenfilename(filetypes=[("Зображення", " ".join("*" + e for e in IMG_EXT))])
        if p:
            self.img_path = p
            self.img = Image.open(p).convert("RGB")
            self.result, self.dets = None, None
            self.update_counts(Counter())
            self.status.config(text=f"{os.path.basename(p)}: {self.img.size[0]}×{self.img.size[1]}")
            self.show()

    def _tiling(self):
        return {"auto": "auto", "on": True, "off": False}[self.tiling.get()]

    def run_model(self, pil):
        # детектуємо з мінімальним порогом 0.05, а повзунки лише фільтрують готовий результат
        return predict(self.model, np.asarray(pil), self.imgsz, conf=0.05, iou=0.5,
                       tiling=self._tiling(), device=self.device)

    def detect(self):
        if self.model is None or self.img is None:
            messagebox.showwarning("Увага", "Спершу завантажте ваги та зображення.")
            return
        self.status.config(text="Обробка…")

        def work():
            import time
            import traceback
            t0 = time.time()
            try:
                dets = self.run_model(self.img)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.after(0, lambda: (self.status.config(text=f"Помилка: {e}"),
                                       messagebox.showerror("Помилка", str(e))))
                return
            dt = time.time() - t0
            self.after(0, lambda: self._done(dets, dt))
        threading.Thread(target=work, daemon=True).start()

    def _done(self, dets, dt):
        self.dets = dets
        self.status.config(text=f"Готово за {dt:.2f} с")
        self.refresh()

    def refresh(self):
        """Перемальовує результат за поточними порогами (модель не запускається повторно)."""
        if self.dets is None:
            return
        d = filter_dets(self.dets, self.thresholds())
        self.result = draw_dets(self.img, d)
        self.update_counts(Counter(int(c) for c in d[:, 5].tolist()))
        self.show()

    def update_counts(self, cnt):
        self.tree.delete(*self.tree.get_children())
        for c, n in sorted(cnt.items()):
            self.tree.insert("", "end", text=CLASSES_UA[c], values=(n,))
        self.tree.insert("", "end", text="Усього", values=(sum(cnt.values()),))

    def show(self):
        im = self.result or self.img
        if im is None:
            return
        cw, ch = max(self.canvas.winfo_width(), 10), max(self.canvas.winfo_height(), 10)
        r = min(cw / im.size[0], ch / im.size[1])
        disp = im.resize((max(1, int(im.size[0] * r)), max(1, int(im.size[1] * r))), Image.LANCZOS)
        self._tk = ImageTk.PhotoImage(disp)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._tk)

    def save(self):
        if self.result is None:
            messagebox.showwarning("Увага", "Немає результату для збереження.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".jpg", filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")])
        if p:
            self.result.save(p)
            self.status.config(text=f"Збережено: {os.path.basename(p)}")

    def process_folder(self):
        if self.model is None:
            messagebox.showwarning("Увага", "Спершу завантажте ваги.")
            return
        src = filedialog.askdirectory(title="Папка із зображеннями")
        if not src:
            return
        dst = filedialog.askdirectory(title="Папка для результатів")
        if not dst:
            return
        files = [f for f in sorted(os.listdir(src)) if f.lower().endswith(IMG_EXT)]
        thr = self.thresholds()   # знімок порогів на момент запуску

        def work():
            rows, total = [], Counter()
            for k, f in enumerate(files):
                im = Image.open(os.path.join(src, f)).convert("RGB")
                d = self.run_model(im)
                d = filter_dets(d, thr)
                draw_dets(im, d).save(os.path.join(dst, os.path.splitext(f)[0] + "_det.jpg"))
                cnt = Counter(int(c) for c in d[:, 5].tolist())
                total.update(cnt)
                rows.append([f] + [cnt.get(i, 0) for i in range(len(CLASSES_UA))] + [len(d)])
                self.after(0, lambda k=k: (self.progress.config(value=100 * (k + 1) / len(files)),
                                           self.status.config(text=f"{k + 1}/{len(files)}: {f}")))
            with open(os.path.join(dst, "summary.csv"), "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh, delimiter=";")
                w.writerow(["файл"] + CLASSES_UA + ["усього"])
                w.writerows(rows)
            self.after(0, lambda: (self.update_counts(total),
                                   messagebox.showinfo("Готово", f"Оброблено {len(files)} зображень.\n"
                                                                 f"Результати та summary.csv у:\n{dst}")))
        threading.Thread(target=work, daemon=True).start()


if __name__ == "__main__":
    App().mainloop()