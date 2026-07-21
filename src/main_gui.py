# -*- coding: utf-8 -*-

import os
import threading
import customtkinter as ctk
from tkinter import filedialog, messagebox

from hht_functions import (
    process_component_pipeline_page2,
    reconstruct_selected_imfs,
    process_combined_signal_page4,
    compute_hvsr_from_marginals
)


class WorkerThread(threading.Thread):
    def __init__(self, target, args=(), callback=None):
        super().__init__(daemon=True)
        self.target = target
        self.args = args
        self.callback = callback

    def run(self):
        try:
            result = self.target(*self.args)
            if self.callback:
                self.callback(result)
        except Exception as e:
            print(f"[ERROR] {e}")


class HHTApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("HHT-HVSR")
        self.geometry("1200x900")
        self.minsize(1280, 820)

        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")

        self.shared = {
            "main_folder": None,
            "station": None,
            "display_name": None
        }

        container = ctk.CTkFrame(self)
        container.pack(fill="both", expand=True)

        self.pages = {}
        for PageClass in (Page1, Page2, Page3, Page4):
            page = PageClass(container, self)
            self.pages[PageClass.__name__] = page
            page.grid(row=0, column=0, sticky="nsew")

        self.show_page("Page1")

    def show_page(self, name: str):
        page = self.pages.get(name)
        if page:
            if hasattr(page, "on_show"):
                try:
                    page.on_show()
                except Exception as e:
                    print(f"on_show error for {name}: {e}")
            page.tkraise()


from customtkinter.windows.widgets import ctk_scrollable_frame
_old_check_if_master_is_canvas = ctk_scrollable_frame.CTkScrollableFrame.check_if_master_is_canvas

def _safe_check_if_master_is_canvas(self, widget):
    if isinstance(widget, str):
        return False
    try:
        return _old_check_if_master_is_canvas(self, widget)
    except Exception:
        return False

ctk_scrollable_frame.CTkScrollableFrame.check_if_master_is_canvas = _safe_check_if_master_is_canvas


def numeric_sort(folder_list):
    def extract_number(name):
        try:
            return int(name.split("-")[-1])
        except:
            return 999999
    return sorted(folder_list, key=extract_number)


from obspy import read, Stream
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import detrend


class Page1(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent)
        self.controller = controller

        title = ctk.CTkLabel(self, text="Trimming & Preview", font=("Arial", 18, "bold"))
        title.pack(pady=10)

        main_frame = ctk.CTkFrame(self)
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)

        left_panel = ctk.CTkFrame(main_frame, width=340)
        left_panel.pack(side="left", fill="y", padx=10, pady=10)
        left_panel.pack_propagate(False)

        ctk.CTkLabel(left_panel, text="Controls", font=("Arial", 14, "bold")).pack(pady=6)

        ctk.CTkButton(left_panel, text="Select Main Folder", command=self.select_main_folder).pack(pady=5, fill="x")
        self.folder_label = ctk.CTkLabel(left_panel, text="No folder selected", wraplength=300, justify="left")
        self.folder_label.pack(pady=5, fill='x')

        ctk.CTkLabel(left_panel, text="Select Station:").pack(pady=(8,4), anchor='w')
        self.station_box = ctk.CTkComboBox(left_panel, values=[], command=self.load_station)
        self.station_box.pack(fill="x", pady=4)
        ctk.CTkButton(left_panel, text="Load", command=self.load_station).pack(pady=4, fill='x')

        ctk.CTkLabel(left_panel, text="Display Name:").pack(pady=(8,4), anchor='w')
        self.display_entry = ctk.CTkEntry(left_panel)
        self.display_entry.pack(fill='x', pady=4)

        ctk.CTkLabel(left_panel, text="Trim Data (%)", font=(None, 11, 'bold')).pack(pady=(12,4), anchor='w')
        trim_row = ctk.CTkFrame(left_panel)
        trim_row.pack(fill='x', pady=4)
        ctk.CTkLabel(trim_row, text="Start (%):").grid(row=0, column=0, padx=(0,6))
        self.trim_start_entry = ctk.CTkEntry(trim_row, width=60)
        self.trim_start_entry.insert(0, "5")
        self.trim_start_entry.grid(row=0, column=1, padx=(0,10))
        ctk.CTkLabel(trim_row, text="End (%):").grid(row=0, column=2, padx=(0,6))
        self.trim_end_entry = ctk.CTkEntry(trim_row, width=60)
        self.trim_end_entry.insert(0, "5")
        self.trim_end_entry.grid(row=0, column=3)

        ctk.CTkButton(left_panel, text="Preview Trim", command=self.preview_trim, fg_color="#1e88e5").pack(pady=8, fill='x')
        ctk.CTkButton(left_panel, text="Save Trim", command=self.save_trimmed_data, fg_color="#43a047").pack(pady=4, fill='x')

        self.progress = ctk.CTkProgressBar(left_panel)
        self.progress.set(0)
        self.progress.pack(fill='x', pady=(12,6))
        self.status = ctk.CTkLabel(left_panel, text="Status: Waiting...")
        self.status.pack(pady=(0,6), anchor='w')

        ctk.CTkButton(left_panel, text="➜ Continue to HHT", command=self.goto_page2, fg_color="#6a1b9a").pack(side='bottom', pady=10, fill='x')

        right_panel = ctk.CTkFrame(main_frame)
        right_panel.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        right_panel.pack_propagate(False)

        plot_frame = ctk.CTkFrame(right_panel)
        plot_frame.pack(fill="both", expand=True)
        plot_frame.configure(height=360)
        plot_frame.pack_propagate(False)

        self.fig, self.axes = plt.subplots(3, 1, figsize=(8, 3.8), sharex=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.log_box = ctk.CTkTextbox(right_panel, height=160)
        self.log_box.pack(fill="x", pady=10)

    def select_main_folder(self):
        folder = filedialog.askdirectory(title="Select Main Folder")
        if folder:
            self.folder_label.configure(text=folder)
            self.controller.shared["main_folder"] = folder
            self.update_station_box()
            self.status.configure(text="✅ Main folder loaded")
            self.log_box.insert("end", f"Main folder: {folder}\n")
            self.log_box.see("end")

    def update_station_box(self):
        main_folder = self.controller.shared.get("main_folder", "")
        if not main_folder:
            return

        folder_list = [f for f in os.listdir(main_folder) if os.path.isdir(os.path.join(main_folder, f))]
        folder_list = numeric_sort(folder_list)
        self.station_box.configure(values=folder_list)

    def load_station(self, selected_value=None):
        sel = self.station_box.get()
        if not sel:
            messagebox.showwarning("Warning", "Please select a station first.")
            return
        self.status.configure(text=f"📂 Station {sel} loaded")
        self.log_box.insert("end", f"Station {sel} loaded.\n")
        self.log_box.see("end")
        self.controller.shared["station"] = sel

    def preview_trim(self):
        main = self.controller.shared.get("main_folder")
        station = self.station_box.get()
        if not main or not station:
            messagebox.showwarning("Warning", "Please select a folder and station first.")
            return

        base = os.path.join(main, station)
        comps = ["Z", "N", "E"]

        self.progress.set(0)
        self.log_box.insert("end", f"▶ Generating trim preview for {station}\n")
        self.log_box.see("end")

        for ax in self.axes:
            ax.clear()

        for i, c in enumerate(comps):
            f = next(
                (os.path.join(base, fn) for fn in os.listdir(base)
                 if fn.upper().endswith(f"{c}.MSEED") or f"CH{c}" in fn.upper()),
                None
            )

            if not f:
                continue

            st = read(f)
            tr = st[0]
            n = len(tr.data)

            try:
                trim_start = float(self.trim_start_entry.get()) / 100.0
                trim_end = float(self.trim_end_entry.get()) / 100.0
            except ValueError:
                messagebox.showwarning("Error", "Please enter numeric values for the trim percentage.")
                return

            s_i, e_i = int(trim_start * n), int(n - trim_end * n)
            d_trim = tr.data[s_i:e_i].astype("float64")

            d_trim = d_trim - np.mean(d_trim)
            d_trim = detrend(d_trim, type="linear")

            times = tr.times("matplotlib")
            times_trim = times[s_i:e_i]

            self.axes[i].plot(times, tr.data, color="gray", alpha=0.5, label="Original")
            self.axes[i].plot(times_trim, d_trim, color="red", lw=0.8, label="Trimmed")
            self.axes[i].set_ylabel(f"{c}-Comp")
            self.axes[i].legend(loc="upper right", fontsize=8)

            self.progress.set((i + 1) / len(comps))
            self.update_idletasks()

        self.axes[-1].set_xlabel("Time (UTC)")
        self.fig.suptitle(f"Trim Preview - {station}")
        import matplotlib.dates as mdates

        self.axes[-1].xaxis.set_major_formatter(
            mdates.DateFormatter("%Y-%m-%d %H:%M:%S")
        )
        self.fig.autofmt_xdate()
        self.canvas.draw()

        self.status.configure(text="✅ Trim preview complete")
        self.log_box.insert("end", "✅ Trim preview complete.\n")
        self.log_box.see("end")
        self.progress.set(1.0)

    def save_trimmed_data(self):
        def plot_single_component(data, sampling_rate, title):
            fig, ax = plt.subplots(figsize=(8, 3))
            t = np.arange(len(data)) / sampling_rate

            ax.plot(t, data, linewidth=0.8)
            ax.set_title(title)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Amplitude")
            ax.grid(True, alpha=0.3)

            fig.tight_layout()
            return fig

        main = self.controller.shared.get("main_folder")
        station = self.station_box.get()
        if not main or not station:
            messagebox.showwarning("Warning", "Please select a folder and station first.")
            return

        base = os.path.join(main, station)
        trim_dir = os.path.join(base, "TRIMMED")
        os.makedirs(trim_dir, exist_ok=True)

        try:
            trim_start = float(self.trim_start_entry.get()) / 100.0
            trim_end = float(self.trim_end_entry.get()) / 100.0
        except ValueError:
            messagebox.showwarning("Error", "Please enter numeric values for the trim percentage.")
            return

        comps = ["Z", "N", "E"]
        self.progress.set(0)

        self.log_box.insert("end", f"▶ Saving trim results for {station}\n")
        self.log_box.see("end")

        for i, c in enumerate(comps):
            f = next(
                (os.path.join(base, fn) for fn in os.listdir(base)
                 if fn.upper().endswith(f"{c}.MSEED") or f"CH{c}" in fn.upper()),
                None
            )

            if not f:
                self.log_box.insert("end", f"⚠ Component {c} not found.\n")
                self.log_box.see("end")
                continue

            try:
                st = read(f)
                tr = st[0]
                n = len(tr.data)
                s_i, e_i = int(trim_start * n), int(n - trim_end * n)
                d_trim = tr.data[s_i:e_i].astype("float64")

                d_trim = d_trim - np.mean(d_trim)
                d_trim = detrend(d_trim, type="linear")

                d_trim = d_trim.astype("float32")

                tr_trim = tr.copy()
                tr_trim.data = d_trim
                tr_trim.stats.npts = len(d_trim)

                if "mseed" in tr_trim.stats:
                    tr_trim.stats.mseed.pop("encoding", None)

                out_f = os.path.join(trim_dir, f"{station}_{c}.mseed")
                Stream([tr_trim]).write(out_f, format="MSEED")

                self.log_box.insert("end", f"✅ {c}-Comp saved: {out_f}\n")
                self.log_box.see("end")

                try:
                    fig_c = plot_single_component(
                        d_trim,
                        tr.stats.sampling_rate,
                        f"{station} - Component {c} (Trimmed)"
                    )
                    out_png = os.path.join(trim_dir, f"{station}_{c}.png")
                    fig_c.savefig(out_png, dpi=150)
                    plt.close(fig_c)

                    self.log_box.insert("end", f"🖼 PNG for component {c} saved: {out_png}\n")
                    self.log_box.see("end")

                except Exception as e:
                    self.log_box.insert("end", f"⚠ Failed to save PNG for component {c}: {e}\n")
                    self.log_box.see("end")

            except Exception as e:
                self.log_box.insert("end", f"❌ Failed to save {c}-Comp: {e}\n")
                self.log_box.see("end")

            self.progress.set((i + 1) / len(comps))
            self.update_idletasks()

        preview_path = os.path.join(trim_dir, "PREVIEW_TRIMMED.png")
        try:
            self.fig.savefig(preview_path, dpi=150)
            self.log_box.insert("end", f"🖼 Preview saved: {preview_path}\n")
        except Exception as e:
            self.log_box.insert("end", f"⚠ Failed to save preview: {e}\n")

        self.status.configure(text=f"✅ Trim saved in {trim_dir}")
        self.log_box.insert("end", "✅ All processes complete.\n")
        self.log_box.see("end")
        self.progress.set(1.0)

    def goto_page2(self):
        sel = self.station_box.get()
        disp = self.display_entry.get().strip()
        if not sel:
            messagebox.showwarning("Warning", "Please select a station first.")
            return
        if not disp:
            messagebox.showwarning("Warning", "Please fill in the Display Name for the plots/output.")
            return

        self.controller.shared["station"] = sel
        self.controller.shared["display_name"] = disp
        self.status.configure(text=f"Status: Station {sel} selected (Display: {disp})")
        self.controller.show_page("Page2")


class Page2(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent)
        self.controller = controller

        ctk.CTkLabel(
            self, text="HHT Processing per Component",
            font=("Arial", 16, "bold")
        ).pack(pady=10)

        main_frame = ctk.CTkFrame(self)
        main_frame.pack(fill='both', expand=True, padx=12, pady=6)

        left = ctk.CTkFrame(main_frame, width=300)
        left.pack(side='left', fill='y', padx=8, pady=8)

        ctk.CTkLabel(left, text='Actions', font=(None, 12, 'bold')).pack(pady=6)
        ctk.CTkButton(
            left, text='Run HHT Analysis (Z,N,E)',
            command=self.run_all_components, fg_color='green'
        ).pack(pady=6)

        ctk.CTkButton(
            left, text='Continue to Select IMF',
            command=lambda: controller.show_page('Page3')
        ).pack(pady=6)

        ctk.CTkButton(
            left, text='Back to Trimming',
            command=lambda: controller.show_page('Page1')
        ).pack(pady=6)

        right = ctk.CTkFrame(main_frame)
        right.pack(side='right', fill='both', expand=True, padx=8, pady=8)

        self.textbox = ctk.CTkTextbox(right, height=480)
        self.textbox.pack(fill='both', expand=True)

        self.progress = ctk.CTkProgressBar(right)
        self.progress.set(0)
        self.progress.pack(fill='x', pady=(6, 8))

        self.status = ctk.CTkLabel(self, text='Ready')
        self.status.pack(side='bottom', pady=6)

    def log(self, msg):
        self.textbox.insert('end', msg + '\n')
        self.textbox.see('end')
        self.update()

    def run_all_components(self):
        main = self.controller.shared.get('main_folder')
        station = self.controller.shared.get('station')
        display_name = self.controller.shared.get('display_name', station)

        if not main or not station:
            messagebox.showwarning('Warning', 'Please select a folder and station in Page1 first.')
            return

        output_root = os.path.join(main, station, 'OUTPUT_HHT')
        os.makedirs(output_root, exist_ok=True)

        comps = ['Z', 'N', 'E']
        total = len(comps)
        self.progress.set(0)
        self.log(f"Starting processing for station: {station} (Display: {display_name})")

        for i, c in enumerate(comps, start=1):
            self.log(f"=== Component {c} ===")
            try:
                res = process_component_pipeline_page2(main, station, c)
                if res:
                    imf_dir = res.get('imf_dir')
                    hhs_dir = res.get('hhs_dir')
                    if imf_dir:
                        self.log(f"- IMF & Analytic Signal saved in: {imf_dir}")
                    if hhs_dir:
                        self.log(f"- HHS saved in: {hhs_dir}")
                    if 'analytic_log_txt' in res:
                        self.log(f"- Analytic Signal log: {res['analytic_log_txt']}")
                else:
                    self.log(f"[FAILED] Component {c}")
            except Exception as e:
                self.log(f"[ERROR] Component {c} -> {e}")

            self.progress.set(i / total)
            self.update_idletasks()

        self.log('✅ All components analyzed successfully!')
        self.status.configure(text='Complete')


from PIL import Image, ImageTk


def numeric_sort_imf(file_list):
    def extract_imf_number(name):
        name = name.upper()
        if "IMF" not in name:
            return 999999

        try:
            part = name.split("IMF")[1]
            return int(''.join(ch for ch in part if ch.isdigit()))
        except:
            return 999999

    return sorted(file_list, key=extract_imf_number)


class Page3(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent)
        self.controller = controller
        self.imf_vars = {'Z': [], 'N': [], 'E': []}
        self.preview_img = None

        ctk.CTkLabel(
            self,
            text='Select IMF for Reconstruction',
            font=("Arial", 16, 'bold')
        ).pack(pady=10)

        mainf = ctk.CTkFrame(self)
        mainf.pack(fill='both', expand=True, padx=12, pady=6)

        cols = ctk.CTkFrame(mainf)
        cols.pack(side='left', fill='both', expand=True)

        for comp in ['Z', 'N', 'E']:
            f = ctk.CTkFrame(cols)
            f.pack(side='left', padx=6, pady=6, fill='both', expand=True)

            ctk.CTkLabel(f, text=f'Component {comp}', font=(None, 12, 'bold')).pack(pady=6)

            sframe = ctk.CTkScrollableFrame(f, width=240, height=360)
            sframe.pack(padx=6, pady=6, fill='both', expand=True)
            setattr(self, f'scroll_{comp}', sframe)

            ctk.CTkButton(
                f,
                text=f'Reconstruct {comp}',
                command=lambda c=comp: self.reconstruct_selected(c)
            ).pack(pady=6)

        right = ctk.CTkFrame(mainf)
        right.pack(side='right', fill='both', expand=True, padx=8)

        self.textbox = ctk.CTkTextbox(right, height=340)
        self.textbox.pack(fill='both', expand=True)

        self.preview_label = ctk.CTkLabel(
            right,
            text="👁 HHS preview will appear here",
            height=200,
            width=360,
            corner_radius=8
        )
        self.preview_label.pack(pady=10)

        nav = ctk.CTkFrame(self)
        nav.pack(side='bottom', pady=8)
        ctk.CTkButton(nav, text='Back to HHT',
                      command=lambda: controller.show_page('Page2')).pack(side='left', padx=8)
        ctk.CTkButton(nav, text='Continue to HVSR',
                      command=lambda: controller.show_page('Page4'),
                      fg_color='green').pack(side='right', padx=8)

    def on_show(self):
        main = self.controller.shared.get('main_folder')
        station = self.controller.shared.get('station')
        if not main or not station:
            return

        for comp in ['Z', 'N', 'E']:
            scroll = getattr(self, f'scroll_{comp}')
            for w in scroll.winfo_children():
                w.destroy()

            imf_dir = os.path.join(main, station, 'OUTPUT_HHT', comp, 'IMF')
            self.imf_vars[comp] = []

            if not os.path.exists(imf_dir):
                ctk.CTkLabel(scroll, text='(No IMF for this component yet)').pack(anchor='w', pady=4, padx=4)
                continue

            files = numeric_sort_imf(
                [f for f in os.listdir(imf_dir) if f.lower().endswith('.csv')]
            )
            if not files:
                ctk.CTkLabel(scroll, text='(IMF folder is empty)').pack(anchor='w', pady=4, padx=4)
                continue

            for fname in files:
                var = ctk.BooleanVar(value=False)
                cb = ctk.CTkCheckBox(
                    scroll,
                    text=fname,
                    variable=var,
                    command=lambda f=fname, c=comp: self.on_checkbox_click(f, c)
                )
                cb.pack(anchor='w', pady=2, padx=4)
                self.imf_vars[comp].append((fname, var))

    def reconstruct_selected(self, comp):
        import pandas as pd

        main = self.controller.shared.get('main_folder')
        station = self.controller.shared.get('station')
        if not main or not station:
            messagebox.showwarning('Warning', 'Please select a station in Page1 first.')
            return

        selected = [int(f.split("_IMF")[1].split(".")[0])
                    for f, var in self.imf_vars.get(comp, []) if var.get()]
        if not selected:
            messagebox.showwarning('Warning', 'Please select at least one IMF for reconstruction.')
            return

        selected_dict = {comp: selected}
        self.textbox.insert('end', f"▶ Reconstructing {comp}: IMF {selected}\n")
        self.textbox.see('end')

        try:
            results = reconstruct_selected_imfs(main, station, selected_dict)
            self.textbox.insert('end', "✅ Reconstruction complete.\n")
            self.textbox.see('end')

            recon_path = results.get(comp)
            if not recon_path or not os.path.exists(recon_path):
                self.textbox.insert('end', "[WARNING] Reconstruction CSV file not found.\n")
                return

            df = pd.read_csv(recon_path)

            plt.figure(figsize=(8, 3))
            plt.plot(df["Time (s)"], df["Amplitude"], color='steelblue')
            plt.title(f"Reconstructed Signal - {comp}")
            plt.xlabel("Time (s)")
            plt.ylabel("Amplitude")
            plt.tight_layout()

            out_png = recon_path.replace(".csv", ".png")
            plt.savefig(out_png)
            plt.close()

            popup = ctk.CTkToplevel(self)
            popup.title(f"Reconstruction Result {comp}")
            popup.geometry("820x420")

            img = Image.open(out_png)
            img = img.resize((780, 320))
            img_tk = ImageTk.PhotoImage(img)

            lbl = ctk.CTkLabel(popup, image=img_tk, text="")
            lbl.image = img_tk
            lbl.pack(pady=12)

            ctk.CTkLabel(
                popup,
                text=f"Reconstruction result saved in:\n{out_png}",
                font=("Arial", 11),
                text_color="gray"
            ).pack(pady=4)

        except Exception as e:
            self.textbox.insert('end', f"[ERROR] Reconstruction failed: {e}\n")
            self.textbox.see('end')

    def on_checkbox_click(self, filename, comp):
        main = self.controller.shared.get('main_folder')
        station = self.controller.shared.get('station')
        if not main or not station:
            return

        try:
            if "IMF" in filename:
                part = filename.split("IMF")[1]
                num = int(''.join(ch for ch in part if ch.isdigit()))
                self.show_hhs_preview(main, station, comp, num)
                self.textbox.insert('end', f"👁 HHS preview {comp} IMF {num}\n")
                self.textbox.see('end')
        except Exception as e:
            self.textbox.insert('end', f"[ERROR preview] {e}\n")
            self.textbox.see('end')

    def show_hhs_preview(self, main, station, comp, imf_num):
        hhs_path = os.path.join(
            main, station, "OUTPUT_HHT", comp, "HHS_PER_IMF",
            f"HHS_IMF{imf_num}_{comp}.png"
        )

        if not os.path.exists(hhs_path):
            self.preview_label.configure(
                text=f"⚠️ HHS file not found for IMF {imf_num} {comp}",
                image=None
            )
            self.textbox.insert('end', f"[WARNING] HHS file not found: {hhs_path}\n")
            return

        try:
            img = Image.open(hhs_path)
            img = img.resize((380, 250))
            self.preview_img = ImageTk.PhotoImage(img)
            self.preview_label.configure(image=self.preview_img, text="")
        except Exception as e:
            self.preview_label.configure(text=f"[ERROR preview] {e}", image=None)
            self.textbox.insert('end', f"[ERROR preview] {e}\n")

        self.textbox.see('end')


class Page4(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent)
        self.controller = controller

        ctk.CTkLabel(
            self,
            text='Hilbert Transform & HVSR',
            font=("Arial", 16, 'bold')
        ).pack(pady=10)

        frame = ctk.CTkFrame(self)
        frame.pack(fill='both', expand=True, padx=12, pady=6)

        left = ctk.CTkFrame(frame, width=280)
        left.pack(side='left', fill='y', padx=8, pady=8)

        ctk.CTkLabel(left, text='Actions', font=(None, 12, 'bold')).pack(pady=6)
        ctk.CTkButton(
            left,
            text='Run Hilbert Transform & Compute HVSR',
            command=self.run_page4,
            fg_color='green'
        ).pack(pady=6)
        ctk.CTkButton(
            left,
            text='Back to Select IMF',
            command=lambda: controller.show_page('Page3')
        ).pack(pady=6)

        right = ctk.CTkFrame(frame)
        right.pack(side='right', fill='both', expand=True, padx=8, pady=8)

        self.textbox = ctk.CTkTextbox(right, height=420)
        self.textbox.pack(fill='both', expand=True)

        self.progress = ctk.CTkProgressBar(right)
        self.progress.set(0)
        self.progress.pack(fill='x', pady=(6, 10))

        self.hvsr_label = ctk.CTkLabel(right, text="📈 H/V graph will appear here", height=280)
        self.hvsr_label.pack(pady=10)

    def show_marginal_popup(self, marginal_paths):
        import pandas as pd

        popup = ctk.CTkToplevel(self)
        popup.title("Marginal Spectrum - 3 Components")
        popup.geometry("1000x420")

        popup.transient(self)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        comps = ["Z", "N", "E"]

        for i, comp in enumerate(comps):
            if comp in marginal_paths and os.path.exists(marginal_paths[comp]):
                df = pd.read_csv(marginal_paths[comp])
                if "Normalized Energy" in df.columns:
                    y = df["Normalized Energy"]
                    ylabel = "Normalized Energy"
                elif "Energy" in df.columns:
                    y = df["Energy"]
                    ylabel = "Energy"
                elif "Amplitude" in df.columns:
                    y = df["Amplitude"]
                    ylabel = "Amplitude"
                else:
                    continue

                axes[i].plot(df["Freq (Hz)"], y)
                axes[i].set_title(f"Marginal {comp}")
                axes[i].set_xlabel("Frequency (Hz)")
                axes[i].set_ylabel(ylabel)
                axes[i].grid(True)
            else:
                axes[i].set_title(f"Marginal {comp} (not found)")
                axes[i].set_axis_off()

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, popup)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def run_page4(self):
        import pandas as pd

        main = self.controller.shared.get('main_folder')
        station = self.controller.shared.get('station')
        display_name = self.controller.shared.get('display_name', station)

        if not main or not station:
            messagebox.showwarning('Warning', 'Please select a station in Page1 first.')
            return

        self.textbox.insert('end', f"▶ Starting Marginal Spectrum & HVSR processing for {station}...\n")
        self.update()
        self.progress.set(0)

        try:
            marginal_paths = process_combined_signal_page4(main, station, fs=100.0)
            self.progress.set(0.5)
            self.textbox.insert('end', "✅ Marginal Spectrum complete for all components.\n")

            try:
                fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                comps = ['Z', 'N', 'E']
                for i, comp in enumerate(comps):
                    if comp in marginal_paths and os.path.exists(marginal_paths[comp]):
                        df = pd.read_csv(marginal_paths[comp])
                        if "Normalized Energy" in df.columns:
                            y = df["Normalized Energy"]
                            ylabel = "Normalized Energy"
                        elif "Energy" in df.columns:
                            y = df["Energy"]
                            ylabel = "Energy"
                        elif "Amplitude" in df.columns:
                            y = df["Amplitude"]
                            ylabel = "Amplitude"
                        else:
                            continue

                        if "Frequency (Hz)" in df.columns:
                            freq = df["Frequency (Hz)"]
                        elif "Freq (Hz)" in df.columns:
                            freq = df["Freq (Hz)"]
                        else:
                            raise KeyError(f"Frequency column not found for {comp}")

                        axes[i].plot(freq, y)
                        axes[i].set_title(f"Marginal {comp}")
                        axes[i].set_xlabel("Frequency (Hz)")
                        axes[i].set_ylabel(ylabel)
                        axes[i].grid(True)

                plt.tight_layout()

                out_dir = os.path.join(main, station, "OUTPUT_HHT", "MARGINAL_PLOTS")
                os.makedirs(out_dir, exist_ok=True)
                out_path = os.path.join(out_dir, f"{station}_Marginal_All.png")
                plt.savefig(out_path, dpi=200)
                plt.close(fig)

                self.textbox.insert('end', f"📁 Marginal Spectrum saved in: {out_path}\n")

                try:
                    self.show_marginal_popup(marginal_paths)
                    self.textbox.insert('end', "🪟 Marginal Spectrum popup displayed successfully.\n")
                except Exception as e:
                    self.textbox.insert('end', f"[WARNING] Failed to display popup: {e}\n")

            except Exception as e:
                self.textbox.insert('end', f"[WARNING] Failed to display/save Marginal: {e}\n")

            base_dir = os.path.join(main, station, "OUTPUT_HHT")
            hvsr_csv, hvsr_png, hvsr_hv, f0, A0 = compute_hvsr_from_marginals(
                marginal_paths=marginal_paths,
                base_dir=base_dir,
                display_name=display_name
            )
            self.progress.set(1.0)

            self.textbox.insert('end', f"✅ HVSR saved in: {hvsr_csv}\n")
            self.textbox.insert('end', f"📁 HVSR plot: {hvsr_png}\n")
            self.textbox.insert('end', f"🎯 f0 = {f0:.3f} Hz | A0 = {A0:.3f}\n")
            self.textbox.insert('end', f"📄 HV file (.hv): {hvsr_hv}\n")
            self.textbox.insert('end', "ℹ HVSR computed from HHT marginal (quadratic mean horizontal)\n")

            self.show_hvsr_plot(hvsr_png)

        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            self.textbox.insert('end', f"[ERROR] Page4 processing failed: {e}\n{tb}\n")

        self.textbox.see('end')

    def show_hvsr_plot(self, img_path):
        try:
            if not os.path.exists(img_path):
                self.textbox.insert('end', f"[WARNING] HVSR PNG file not found: {img_path}\n")
                return

            img = Image.open(img_path)
            img = img.resize((520, 320))
            self.hvsr_img = ImageTk.PhotoImage(img)
            self.hvsr_label.configure(image=self.hvsr_img, text="")
            self.textbox.insert('end', "👁 HVSR graph displayed successfully in the GUI.\n")

        except Exception as e:
            self.textbox.insert('end', f"[ERROR displaying HVSR] {e}\n")

        self.textbox.see('end')


if __name__ == '__main__':
    app = HHTApp()
    app.mainloop()
