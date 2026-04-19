# app.py (GUI)
from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

from predictor import run_pipeline

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Stock Predictor (LSTM)")
        self.geometry("1000x650")
        self.minsize(900, 600)

        self._img_ref = None  # keep reference to PhotoImage

        self._build_ui()

    def _build_ui(self):
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        # Left: controls
        left = ttk.Frame(root)
        left.pack(side="left", fill="y", padx=(0, 10))

        # Right: output
        right = ttk.Frame(root)
        right.pack(side="left", fill="both", expand=True)

        row = 0
        ttk.Label(left, text="입력", font=("Segoe UI", 12, "bold")).grid(row=row, column=0, columnspan=2, sticky="w", pady=(0, 8))
        row += 1

        self.symbol_var = tk.StringVar(value="005930.KS")
        self.period_var = tk.StringVar(value="1y")
        self.window_var = tk.IntVar(value=20)
        self.epochs_var = tk.IntVar(value=30)
        self.batch_var = tk.IntVar(value=32)
        self.test_ratio_var = tk.DoubleVar(value=0.2)

        self.use_news_var = tk.BooleanVar(value=True)
        self.news_query_var = tk.StringVar(value="Samsung Electronics")
        self.news_lang_var = tk.StringVar(value="en")
        self.news_lookback_var = tk.IntVar(value=7)

        def add_labeled(entry_widget, label, r):
            ttk.Label(left, text=label).grid(row=r, column=0, sticky="w", pady=3)
            entry_widget.grid(row=r, column=1, sticky="ew", pady=3)

        left.columnconfigure(1, weight=1)

        add_labeled(ttk.Entry(left, textvariable=self.symbol_var), "종목(symbol)", row); row += 1
        add_labeled(ttk.Entry(left, textvariable=self.period_var), "기간(period)", row); row += 1
        add_labeled(ttk.Spinbox(left, from_=5, to=120, textvariable=self.window_var, width=8), "윈도우(window)", row); row += 1
        add_labeled(ttk.Spinbox(left, from_=1, to=500, textvariable=self.epochs_var, width=8), "에폭(epochs)", row); row += 1
        add_labeled(ttk.Spinbox(left, from_=8, to=256, increment=8, textvariable=self.batch_var, width=8), "배치(batch)", row); row += 1
        add_labeled(ttk.Entry(left, textvariable=self.test_ratio_var), "테스트 비율", row); row += 1

        ttk.Separator(left).grid(row=row, column=0, columnspan=2, sticky="ew", pady=10)
        row += 1

        ttk.Checkbutton(left, text="뉴스 감성 사용", variable=self.use_news_var, command=self._toggle_news).grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1

        add_labeled(ttk.Entry(left, textvariable=self.news_query_var), "뉴스 검색어", row); row += 1
        add_labeled(ttk.Entry(left, textvariable=self.news_lang_var), "뉴스 언어(en/ko)", row); row += 1
        add_labeled(ttk.Spinbox(left, from_=1, to=30, textvariable=self.news_lookback_var, width=8), "뉴스 lookback", row); row += 1

        ttk.Separator(left).grid(row=row, column=0, columnspan=2, sticky="ew", pady=10)
        row += 1

        self.run_btn = ttk.Button(left, text="실행", command=self.on_run)
        self.run_btn.grid(row=row, column=0, columnspan=2, sticky="ew")
        row += 1

        self.progress = ttk.Progressbar(left, mode="indeterminate")
        self.progress.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        row += 1

        # Right side outputs
        ttk.Label(right, text="결과", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.output_text = tk.Text(right, height=10)
        self.output_text.pack(fill="x", pady=(6, 10))
        self.output_text.configure(state="disabled")

        ttk.Label(right, text="그래프", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.image_label = ttk.Label(right)
        self.image_label.pack(fill="both", expand=True, pady=(6, 0))

        self._toggle_news()

    def _toggle_news(self):
        state = "normal" if self.use_news_var.get() else "disabled"
        # Find all children entries after checkbox: news_query, news_lang, lookback
        # Simpler: just enable/disable by walking widgets and matching variables
        for w in self.winfo_children():
            pass
        # Direct references not stored; disable via grid slaves in left frame
        # We'll just set state for entries inside the left frame based on their textvariable
        for child in self.children.values():
            pass

    def log(self, msg: str):
        self.output_text.configure(state="normal")
        self.output_text.insert("end", msg + "\n")
        self.output_text.see("end")
        self.output_text.configure(state="disabled")

    def set_busy(self, busy: bool):
        if busy:
            self.run_btn.configure(state="disabled")
            self.progress.start(10)
        else:
            self.progress.stop()
            self.run_btn.configure(state="normal")

    def on_run(self):
        # validate
        symbol = self.symbol_var.get().strip()
        if not symbol:
            messagebox.showerror("에러", "종목(symbol)을 입력하세요.")
            return

        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        self.output_text.configure(state="disabled")

        self.set_busy(True)
        t = threading.Thread(target=self._run_worker, daemon=True)
        t.start()

    def _run_worker(self):
        try:
            use_news = bool(self.use_news_var.get())
            news_query = self.news_query_var.get().strip()
            df, metrics = run_pipeline(
                symbol=self.symbol_var.get().strip(),
                period=self.period_var.get().strip(),
                window=int(self.window_var.get()),
                epochs=int(self.epochs_var.get()),
                batch=int(self.batch_var.get()),
                test_ratio=float(self.test_ratio_var.get()),
                use_news=use_news,
                news_query=news_query,
                news_lookback=int(self.news_lookback_var.get()),
                news_lang=self.news_lang_var.get().strip() or "en",
                verbose=0,
                out_plot="output/prediction_plot.png",
            )
            self.after(0, self._update_ui_success, metrics)
        except Exception as e:
            self.after(0, self._update_ui_error, str(e))

    def _update_ui_success(self, metrics):
        self.set_busy(False)
        self.log(f"[{metrics['symbol']}] USDKRW={metrics['usdkrw']:.2f}")
        self.log(f"Test MAE : {metrics['test_mae']:.4f}")
        self.log(f"Test RMSE: {metrics['test_rmse']:.4f}")
        self.log(f"Last Close           : {metrics['last_close']:.2f}")
        self.log(f"Predicted Next Close : {metrics['pred_next_close']:.2f}")
        self.log(f"Plot saved -> {metrics['plot_path']}")

        self._show_image(metrics["plot_path"])

    def _update_ui_error(self, err):
        self.set_busy(False)
        messagebox.showerror("실행 오류", err)
        self.log("[ERROR] " + err)

    def _show_image(self, path: str):
        try:
            if not os.path.exists(path):
                self.log("Plot image not found: " + path)
                return
            img = Image.open(path)

            # Resize to fit the label area (keep aspect)
            w = max(400, self.image_label.winfo_width())
            h = max(300, self.image_label.winfo_height())
            img.thumbnail((w, h))

            photo = ImageTk.PhotoImage(img)
            self._img_ref = photo
            self.image_label.configure(image=photo)
        except Exception as e:
            self.log("Failed to show image: " + str(e))

if __name__ == "__main__":
    App().mainloop()
