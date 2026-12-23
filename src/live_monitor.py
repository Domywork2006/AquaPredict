"""Desktop monitor for Model 5. Run with --help for serial and replay options."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import csv
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import pandas as pd
from model_5_live import LiveEstimator, ROOT, TIME, TEMP, DO


def serial_reader(port, baud, events, stop):
    try:
        if sys.platform == 'win32':
            if not re.fullmatch(r'COM[1-9][0-9]*', port, re.IGNORECASE):
                raise ValueError('Use a Windows port such as COM3.')
            process = subprocess.Popen(
                ['powershell.exe', '-NoProfile', '-NonInteractive', '-File',
                 str(ROOT / 'src/read_serial.ps1'), '-Port', port, '-Baud', str(baud)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding='utf-8', errors='replace', creationflags=subprocess.CREATE_NO_WINDOW)
            def stop_process():
                stop.wait()
                if process.poll() is None:
                    process.terminate()
            threading.Thread(target=stop_process, daemon=True).start()
            events.put(('status', f'Opening {port}'))
            try:
                for line in process.stdout:
                    try:
                        item = json.loads(line)
                        events.put(('reading', (item.get('timestamp') or datetime.now().isoformat(timespec='seconds'),
                                                item['ph'], item['temperature_c'], None)))
                    except (ValueError, KeyError, TypeError):
                        events.put(('status', f'Serial message: {line.strip()[:160]}'))
                if not stop.is_set():
                    events.put(('error', f'Serial reader stopped with code {process.wait()}. Check the port and connection.'))
            finally:
                if process.poll() is None:
                    process.terminate()
                process.stdout.close()
            return
        import serial
        with serial.Serial(port, baud, timeout=1) as device:
            events.put(('status', f'Connected to {port}'))
            while not stop.is_set():
                raw = device.readline()
                if raw:
                    try:
                        item = json.loads(raw.decode('utf-8').strip())
                        events.put(('reading', (item.get('timestamp') or datetime.now().isoformat(timespec='seconds'),
                                                item['ph'], item['temperature_c'], None)))
                    except (ValueError, KeyError, TypeError, UnicodeError) as exc:
                        events.put(('status', f'Invalid serial reading: {exc}'))
    except Exception as exc:
        events.put(('error', f'Serial connection failed: {exc}. Install pyserial and check the port.'))


def replay_reader(events, stop, interval):
    try:
        data = pd.read_csv(ROOT / 'data/processed/fwi_continuous_clean.csv', parse_dates=[TIME])
        pond = sorted(data['pond_id'].unique())[0]
        rows = (data[data.pond_id == pond].groupby(TIME)[['pH', TEMP, DO]].mean().sort_index())
        events.put(('status', f'Historical replay: {pond}'))
        for stamp, row in rows.iterrows():
            if stop.is_set():
                break
            events.put(('reading', (stamp, row['pH'], row[TEMP], row[DO])))
            stop.wait(interval)
        events.put(('status', 'Replay finished'))
    except Exception as exc:
        events.put(('error', f'Replay failed: {exc}'))


class Monitor:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.estimator = LiveEstimator()
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.values = deque(maxlen=100)
        self.last_reading = None
        self.log_path = Path(args.log)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        root.title('AquaPredict | Virtual DO monitor')
        root.geometry('800x570')
        panel = ttk.Frame(root, padding=18)
        panel.pack(fill='both', expand=True)
        ttk.Label(panel, text='AquaPredict', font=('Segoe UI', 22, 'bold')).pack(anchor='w')
        ttk.Label(panel, text='Virtual dissolved oxygen monitor', font=('Segoe UI', 13)).pack(anchor='w')
        self.status = tk.StringVar(value='Waiting for readings')
        ttk.Label(panel, textvariable=self.status).pack(anchor='w', pady=(8, 12))
        cards = ttk.Frame(panel)
        cards.pack(fill='x')
        self.fields = [tk.StringVar(value='—') for _ in range(3)]
        for title, value in zip(('Measured pH', 'Measured temperature', 'Estimated DO'), self.fields):
            card = ttk.LabelFrame(cards, text=title, padding=12)
            card.pack(side='left', fill='x', expand=True, padx=4)
            ttk.Label(card, textvariable=value, font=('Segoe UI', 18, 'bold')).pack()
        self.detail = tk.StringVar(value='No prediction yet')
        ttk.Label(panel, textvariable=self.detail, wraplength=730).pack(anchor='w', pady=12)
        self.chart = tk.Canvas(panel, height=210, background='#102b38', highlightthickness=0)
        self.chart.pack(fill='both', expand=True)
        self.chart.bind('<Configure>', lambda _: self.draw())
        ttk.Label(panel, text='Estimated DO trend (mg/L) · each point is one reading').pack(anchor='w')
        self.reference = tk.StringVar(value='Reference DO unavailable')
        ttk.Label(panel, textvariable=self.reference).pack(anchor='w', pady=5)
        ttk.Label(panel, text='Experimental estimate. Low-DO detection was poor in testing. Verify with a calibrated DO meter.',
                  wraplength=730, foreground='#a33b16').pack(anchor='w', pady=6)
        ttk.Button(panel, text='Stop', command=self.close).pack(anchor='e')
        root.protocol('WM_DELETE_WINDOW', self.close)
        if args.demo:
            target, params = replay_reader, (self.events, self.stop, args.interval)
        else:
            target, params = serial_reader, (args.port, args.baud, self.events, self.stop)
        threading.Thread(target=target, args=params, daemon=True).start()
        root.after(200, self.poll)

    def draw(self):
        c = self.chart
        c.delete('all')
        w, h = max(c.winfo_width(), 100), max(c.winfo_height(), 100)
        if not self.values:
            c.create_text(w / 2, h / 2, text='Waiting for data', fill='white')
            return
        top = max(5, max(self.values) * 1.1)
        for tick in range(5):
            val = top * tick / 4
            y = h - 20 - val / top * (h - 40)
            c.create_line(42, y, w - 12, y, fill='#335260')
            c.create_text(20, y, text=f'{val:.1f}', fill='#bed7df')
        points = []
        for i, val in enumerate(self.values):
            points.extend((42 + i / max(1, len(self.values)-1) * (w-56),
                           h-20-val/top*(h-40)))
        if len(points) >= 4:
            c.create_line(*points, fill='#4ed9b4', width=2)
        elif points:
            x, y = points
            c.create_oval(x-3, y-3, x+3, y+3, fill='#4ed9b4')

    def reading(self, stamp, ph, temp, reference):
        result = self.estimator.predict(ph, temp, stamp)
        self.last_reading = time.monotonic()
        estimate = result['estimated_do_mg_l']
        self.fields[0].set(f'{float(ph):.2f}')
        self.fields[1].set(f'{float(temp):.1f} °C')
        self.fields[2].set(f'{estimate:.2f} mg/L')
        self.values.append(estimate)
        self.draw()
        warning = ' · Outside training range' if result['outside_training_range'] else ''
        self.detail.set(f"{result['timestamp']} · {result['mode']}{warning}")
        self.status.set('Historical replay' if self.args.demo else f'Live · {self.args.port}')
        if reference is not None:
            self.reference.set(f'Replay reference DO {reference:.2f} mg/L · absolute error {abs(reference-estimate):.2f} mg/L')
        with self.log_path.open('a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['timestamp', 'ph', 'temperature_c', 'estimated_do_mg_l',
                                                   'mode', 'outside_training_range', 'reference_do_mg_l'])
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow({'timestamp': result['timestamp'], 'ph': ph, 'temperature_c': temp,
                             'estimated_do_mg_l': estimate, 'mode': result['mode'],
                             'outside_training_range': result['outside_training_range'],
                             'reference_do_mg_l': reference})

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == 'reading':
                    try:
                        self.reading(*value)
                    except (ValueError, TypeError, OSError) as exc:
                        self.status.set(f'Reading rejected: {exc}')
                else:
                    self.status.set(value)
        except queue.Empty:
            pass
        if not self.args.demo and self.last_reading and time.monotonic() - self.last_reading > 30:
            for field in self.fields:
                field.set('—')
            self.status.set('No fresh readings for 30 seconds')
        self.root.after(200, self.poll)

    def close(self):
        self.stop.set()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--demo', action='store_true', help='Replay historical pond data')
    source.add_argument('--port', help='Serial port, for example COM3')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--interval', type=float, default=0.5, help='Seconds between replay readings')
    parser.add_argument('--log', default=str(ROOT / 'logs/model_5_readings.csv'))
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error('--interval must be positive')
    root = tk.Tk()
    Monitor(root, args)
    root.mainloop()


if __name__ == '__main__':
    main()
