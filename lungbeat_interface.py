import json
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

CLASSIFIER = PROJECT_ROOT / "final_classifier1.py"


# ============================================================
# GUI
# ============================================================

class LungBeatInterface:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "LungBeat DLBEA - AI Respiratory Disease Analysis"
        )

        self.root.geometry(
            "1250x820"
        )

        self.root.minsize(
            1050,
            700
        )

        self.root.configure(
            bg="#f3f6f9"
        )

        self.wav_path = tk.StringVar()

        self.csi_path = tk.StringVar()

        self.status = tk.StringVar(
            value="Ready for analysis"
        )

        self.cards = {}

        self.build_styles()

        self.build_header()

        self.build_input()

        self.build_results()

        self.build_footer()


    # ========================================================
    # STYLE
    # ========================================================

    def build_styles(self):

        style = ttk.Style()

        try:
            style.theme_use(
                "clam"
            )
        except Exception:
            pass

        style.configure(
            "TButton",
            font=("Segoe UI", 10),
            padding=8
        )

        style.configure(
            "Run.TButton",
            font=("Segoe UI", 12, "bold"),
            padding=12
        )


    # ========================================================
    # HEADER
    # ========================================================

    def build_header(self):

        header = tk.Frame(
            self.root,
            bg="#17324d",
            height=105
        )

        header.pack(
            fill="x"
        )

        tk.Label(
            header,
            text="LungBeat DLBEA",
            font=("Segoe UI", 26, "bold"),
            fg="white",
            bg="#17324d"
        ).pack(
            anchor="w",
            padx=30,
            pady=(20, 0)
        )

        tk.Label(
            header,
            text=(
                "AI-Based Multi-Specialist "
                "Respiratory Disease Analysis System"
            ),
            font=("Segoe UI", 11),
            fg="#d7e4ef",
            bg="#17324d"
        ).pack(
            anchor="w",
            padx=32,
            pady=(3, 18)
        )


    # ========================================================
    # INPUT
    # ========================================================

    def build_input(self):

        outer = tk.Frame(
            self.root,
            bg="#f3f6f9"
        )

        outer.pack(
            fill="x",
            padx=20,
            pady=18
        )

        card = tk.Frame(
            outer,
            bg="white",
            highlightbackground="#d8dee5",
            highlightthickness=1
        )

        card.pack(
            fill="x"
        )

        tk.Label(
            card,
            text="INPUT DATA",
            font=("Segoe UI", 12, "bold"),
            fg="#17324d",
            bg="white"
        ).grid(
            row=0,
            column=0,
            columnspan=3,
            sticky="w",
            padx=22,
            pady=(18, 12)
        )


        # ----------------------------------------------------
        # WAV
        # ----------------------------------------------------

        tk.Label(
            card,
            text="Lung Audio WAV",
            font=("Segoe UI", 10, "bold"),
            bg="white"
        ).grid(
            row=1,
            column=0,
            sticky="w",
            padx=(22, 10),
            pady=8
        )

        tk.Entry(
            card,
            textvariable=self.wav_path,
            font=("Segoe UI", 10),
            relief="solid",
            bd=1
        ).grid(
            row=1,
            column=1,
            sticky="ew",
            padx=5,
            pady=8
        )

        ttk.Button(
            card,
            text="Browse WAV",
            command=self.select_wav
        ).grid(
            row=1,
            column=2,
            padx=(5, 22),
            pady=8
        )


        # ----------------------------------------------------
        # CSI
        # ----------------------------------------------------

        tk.Label(
            card,
            text="Neoplastic CSI Image",
            font=("Segoe UI", 10, "bold"),
            bg="white"
        ).grid(
            row=2,
            column=0,
            sticky="w",
            padx=(22, 10),
            pady=8
        )

        tk.Entry(
            card,
            textvariable=self.csi_path,
            font=("Segoe UI", 10),
            relief="solid",
            bd=1
        ).grid(
            row=2,
            column=1,
            sticky="ew",
            padx=5,
            pady=8
        )

        ttk.Button(
            card,
            text="Browse CSI",
            command=self.select_csi
        ).grid(
            row=2,
            column=2,
            padx=(5, 22),
            pady=8
        )

        card.columnconfigure(
            1,
            weight=1
        )


        # ----------------------------------------------------
        # BUTTONS
        # ----------------------------------------------------

        buttons = tk.Frame(
            card,
            bg="white"
        )

        buttons.grid(
            row=3,
            column=0,
            columnspan=3,
            pady=(16, 20)
        )

        self.run_button = ttk.Button(
            buttons,
            text="?  RUN FULL ANALYSIS",
            style="Run.TButton",
            command=self.start_analysis
        )

        self.run_button.pack(
            side="left",
            padx=7
        )

        ttk.Button(
            buttons,
            text="Clear",
            command=self.clear_all
        ).pack(
            side="left",
            padx=7
        )


    # ========================================================
    # RESULT AREA
    # ========================================================

    def build_results(self):

        outer = tk.Frame(
            self.root,
            bg="#f3f6f9"
        )

        outer.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=(0, 15)
        )

        tk.Label(
            outer,
            text="SPECIALIST MODEL RESULTS",
            font=("Segoe UI", 12, "bold"),
            fg="#17324d",
            bg="#f3f6f9"
        ).pack(
            anchor="w",
            pady=(0, 8)
        )

        canvas_frame = tk.Frame(
            outer,
            bg="#f3f6f9"
        )

        canvas_frame.pack(
            fill="both",
            expand=True
        )

        canvas = tk.Canvas(
            canvas_frame,
            bg="#f3f6f9",
            highlightthickness=0
        )

        scrollbar = ttk.Scrollbar(
            canvas_frame,
            orient="vertical",
            command=canvas.yview
        )

        self.result_frame = tk.Frame(
            canvas,
            bg="#f3f6f9"
        )

        window = canvas.create_window(
            (0, 0),
            window=self.result_frame,
            anchor="nw"
        )

        self.result_frame.bind(
            "<Configure>",
            lambda event:
            canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas.bind(
            "<Configure>",
            lambda event:
            canvas.itemconfigure(
                window,
                width=event.width
            )
        )

        canvas.configure(
            yscrollcommand=scrollbar.set
        )

        canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )


        diseases = [
            (
                "Obstructive",
                "CNN-BiLSTM"
            ),
            (
                "Pleural",
                "ResNet18"
            ),
            (
                "Restrictive / ILD",
                "5-Fold ResNet18"
            ),
            (
                "Vascular",
                "ResNet18"
            ),
            (
                "Infectious",
                "CNN"
            ),
            (
                "Neoplastic",
                "5-Fold Group-Aware ResNet18"
            )
        ]


        for i, (disease, model) in enumerate(
            diseases
        ):

            card = self.create_result_card(
                disease,
                model
            )

            card.grid(
                row=i // 2,
                column=i % 2,
                sticky="nsew",
                padx=6,
                pady=6
            )

        self.result_frame.columnconfigure(
            0,
            weight=1
        )

        self.result_frame.columnconfigure(
            1,
            weight=1
        )


    # ========================================================
    # RESULT CARD
    # ========================================================

    def create_result_card(
        self,
        disease,
        model
    ):

        card = tk.Frame(
            self.result_frame,
            bg="white",
            highlightbackground="#d8dee5",
            highlightthickness=1
        )

        header = tk.Frame(
            card,
            bg="#e8f0f7"
        )

        header.pack(
            fill="x"
        )

        tk.Label(
            header,
            text=disease,
            font=("Segoe UI", 13, "bold"),
            fg="#17324d",
            bg="#e8f0f7"
        ).pack(
            side="left",
            padx=15,
            pady=10
        )

        tk.Label(
            header,
            text=model,
            font=("Segoe UI", 9),
            fg="#587080",
            bg="#e8f0f7"
        ).pack(
            side="right",
            padx=15
        )


        body = tk.Frame(
            card,
            bg="white"
        )

        body.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=12
        )


        prediction = tk.Label(
            body,
            text="Awaiting analysis",
            font=("Segoe UI", 18, "bold"),
            fg="#687681",
            bg="white"
        )

        prediction.pack(
            anchor="w"
        )


        confidence = tk.Label(
            body,
            text="",
            font=("Segoe UI", 10, "bold"),
            fg="#4d5c67",
            bg="white"
        )

        confidence.pack(
            anchor="w",
            pady=(3, 3)
        )


        calibration = tk.Label(
            body,
            text="",
            font=("Segoe UI", 8),
            fg="#587080",
            bg="white"
        )

        calibration.pack(
            anchor="w",
            pady=(0, 7)
        )


        probability_frame = tk.Frame(
            body,
            bg="white"
        )

        probability_frame.pack(
            fill="x"
        )


        status = tk.Label(
            body,
            text="",
            font=("Segoe UI", 9),
            fg="#9a4d4d",
            bg="white",
            justify="left"
        )

        status.pack(
            anchor="w",
            pady=(8, 0)
        )


        self.cards[disease] = {

            "prediction":
                prediction,

            "confidence":
                confidence,

            "calibration":
                calibration,

            "probabilities":
                probability_frame,

            "status":
                status
        }

        return card


    # ========================================================
    # FILE BROWSING
    # ========================================================

    def select_wav(self):

        path = filedialog.askopenfilename(
            title="Select Lung Audio",
            filetypes=[
                (
                    "WAV files",
                    "*.wav"
                ),
                (
                    "All files",
                    "*.*"
                )
            ]
        )

        if path:
            self.wav_path.set(
                path
            )


    def select_csi(self):

        path = filedialog.askopenfilename(
            title="Select Neoplastic CSI Image",
            filetypes=[
                (
                    "Image files",
                    "*.png *.jpg *.jpeg *.bmp *.webp"
                ),
                (
                    "All files",
                    "*.*"
                )
            ]
        )

        if path:
            self.csi_path.set(
                path
            )


    # ========================================================
    # START ANALYSIS
    # ========================================================

    def start_analysis(self):

        wav = self.wav_path.get().strip()

        if not wav:

            messagebox.showwarning(
                "Input Required",
                "Please select a WAV file first."
            )

            return


        if not Path(wav).exists():

            messagebox.showerror(
                "File Not Found",
                f"WAV file does not exist:\n\n{wav}"
            )

            return


        if not CLASSIFIER.exists():

            messagebox.showerror(
                "Classifier Missing",
                f"Could not find:\n\n{CLASSIFIER}"
            )

            return


        self.run_button.config(
            state="disabled"
        )

        self.status.set(
            "Running all specialist models..."
        )

        self.set_running()


        thread = threading.Thread(
            target=self.run_classifier,
            daemon=True
        )

        thread.start()


    # ========================================================
    # RUN CLASSIFIER
    # ========================================================

    def run_classifier(self):

        wav = self.wav_path.get().strip()

        csi = self.csi_path.get().strip()


        command = [
            sys.executable,
            str(CLASSIFIER),
            "--wav",
            wav
        ]


        if csi:

            command.extend(
                [
                    "--neoplastic-image",
                    csi
                ]
            )


        try:

            process = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(PROJECT_ROOT)
            )


            stdout = process.stdout.strip()

            stderr = process.stderr.strip()


            if process.returncode != 0:

                raise RuntimeError(
                    stderr
                    if stderr
                    else stdout
                )


            # ------------------------------------------------
            # Extract JSON from classifier output
            # ------------------------------------------------

            start = stdout.find(
                "{"
            )

            if start < 0:

                raise RuntimeError(
                    "Classifier did not return JSON output.\n\n"
                    + stdout
                )


            json_text = stdout[
                start:
            ]


            report = json.loads(
                json_text
            )


            self.root.after(
                0,
                self.show_report,
                report
            )


        except Exception as error:

            self.root.after(
                0,
                self.analysis_error,
                str(error)
            )


    # ========================================================
    # RUNNING DISPLAY
    # ========================================================

    def set_running(self):

        for card in self.cards.values():

            card["prediction"].config(
                text="Running...",
                fg="#687681"
            )

            card["confidence"].config(
                text=""
            )

            card["calibration"].config(
                text=""
            )

            card["status"].config(
                text=""
            )


            for widget in (
                card["probabilities"].winfo_children()
            ):

                widget.destroy()


    # ========================================================
    # DISPLAY REPORT
    # ========================================================

    def show_report(
        self,
        report
    ):

        self.run_button.config(
            state="normal"
        )

        self.status.set(
            "Analysis completed"
        )


        branches = report.get(
            "branches",
            {}
        )


        mapping = {

            "obstructive":
                "Obstructive",

            "pleural":
                "Pleural",

            "restrictive_ild":
                "Restrictive / ILD",

            "vascular":
                "Vascular",

            "infectious":
                "Infectious",

            "neoplastic":
                "Neoplastic"
        }


        for json_name, display_name in mapping.items():

            result = branches.get(
                json_name
            )


            if result is None:
                continue


            self.display_branch(
                display_name,
                result
            )


    # ========================================================
    # DISPLAY BRANCH
    # ========================================================

    def display_branch(
        self,
        disease,
        result
    ):

        if disease not in self.cards:
            return


        card = self.cards[disease]


        status = result.get(
            "status"
        )


        # ----------------------------------------------------
        # ERROR
        # ----------------------------------------------------

        if status == "ERROR":

            card["prediction"].config(
                text="ERROR",
                fg="#c0392b"
            )

            card["confidence"].config(
                text=""
            )

            card["calibration"].config(
                text=""
            )

            card["status"].config(
                text=result.get(
                    "error",
                    ""
                ),
                fg="#c0392b"
            )

            return


        # ----------------------------------------------------
        # NOT RUN
        # ----------------------------------------------------

        if status == "NOT_RUN":

            card["prediction"].config(
                text="NOT RUN",
                fg="#9a7b25"
            )

            card["confidence"].config(
                text=""
            )

            card["calibration"].config(
                text=""
            )

            card["status"].config(
                text=result.get(
                    "reason",
                    ""
                ),
                fg="#9a7b25"
            )

            return


        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        prediction = result.get(
            "prediction",
            "Unknown"
        )


        # ----------------------------------------------------
        # NEW FIELD + BACKWARD COMPATIBILITY
        # ----------------------------------------------------

        probability = result.get(
            "probability_percent",
            result.get(
                "confidence_percent",
                0
            )
        )


        try:

            probability = float(
                probability
            )

        except (
            TypeError,
            ValueError
        ):

            probability = 0.0


        calibrated = bool(
            result.get(
                "calibrated",
                False
            )
        )


        calibration_method = result.get(
            "calibration_method",
            "None"
        )


        # ----------------------------------------------------
        # Prediction text
        # ----------------------------------------------------

        card["prediction"].config(
            text=prediction,
            fg="#1f7045"
        )


        # ----------------------------------------------------
        # Probability wording
        # ----------------------------------------------------

        if calibrated:

            card["confidence"].config(
                text=(
                    f"Calibrated probability: "
                    f"{probability:.4f}%"
                )
            )

        else:

            card["confidence"].config(
                text=(
                    f"Model probability: "
                    f"{probability:.4f}%"
                )
            )


        # ----------------------------------------------------
        # Calibration status
        # ----------------------------------------------------

        if calibrated:

            temperature = result.get(
                "temperature"
            )

            if temperature is not None:

                card["calibration"].config(
                    text=(
                        "Calibration: "
                        f"{calibration_method} "
                        f"(T={float(temperature):.6f})"
                    ),
                    fg="#1f7045"
                )

            else:

                card["calibration"].config(
                    text=(
                        "Calibration: "
                        f"{calibration_method}"
                    ),
                    fg="#1f7045"
                )

        else:

            card["calibration"].config(
                text=(
                    "Calibration: not applied"
                ),
                fg="#8a6d3b"
            )


        # ----------------------------------------------------
        # Probability bars
        # ----------------------------------------------------

        frame = card["probabilities"]


        for widget in frame.winfo_children():

            widget.destroy()


        # NEW FIELD + OLD FIELD COMPATIBILITY
        probabilities = result.get(
            "probabilities_percent",
            result.get(
                "probabilities",
                {}
            )
        )


        if not isinstance(
            probabilities,
            dict
        ):

            probabilities = {}


        for label, value in probabilities.items():

            try:

                numeric_value = float(
                    value
                )

            except (
                TypeError,
                ValueError
            ):

                numeric_value = 0.0


            numeric_value = max(
                0.0,
                min(
                    100.0,
                    numeric_value
                )
            )


            row = tk.Frame(
                frame,
                bg="white"
            )

            row.pack(
                fill="x",
                pady=2
            )


            tk.Label(
                row,
                text=str(label),
                width=24,
                anchor="w",
                bg="white",
                font=("Segoe UI", 9)
            ).pack(
                side="left"
            )


            bar_bg = tk.Frame(
                row,
                bg="#e2e7eb",
                height=10
            )

            bar_bg.pack(
                side="left",
                fill="x",
                expand=True,
                padx=5
            )


            bar = tk.Frame(
                bar_bg,
                bg="#3d7ea6",
                height=10
            )

            bar.place(
                relx=0,
                rely=0,
                relwidth=(
                    numeric_value / 100.0
                ),
                relheight=1
            )


            tk.Label(
                row,
                text=(
                    f"{numeric_value:.4f}%"
                ),
                width=10,
                anchor="e",
                bg="white",
                font=(
                    "Segoe UI",
                    9,
                    "bold"
                )
            ).pack(
                side="right"
            )


        # ----------------------------------------------------
        # Extra information
        # ----------------------------------------------------

        extra_lines = []


        ensemble = result.get(
            "ensemble"
        )

        if ensemble:

            extra_lines.append(
                str(ensemble)
            )


        fold_count = result.get(
            "fold_count"
        )

        if fold_count:

            extra_lines.append(
                f"Folds: {fold_count}"
            )


        feature_shape = result.get(
            "feature_shape"
        )

        if feature_shape:

            extra_lines.append(
                f"Feature shape: {feature_shape}"
            )


        if extra_lines:

            card["status"].config(
                text="\n".join(
                    extra_lines
                ),
                fg="#587080"
            )

        else:

            card["status"].config(
                text=""
            )


    # ========================================================
    # ERROR
    # ========================================================

    def analysis_error(
        self,
        error
    ):

        self.run_button.config(
            state="normal"
        )

        self.status.set(
            "Analysis failed"
        )

        messagebox.showerror(
            "Analysis Error",
            error
        )


    # ========================================================
    # CLEAR
    # ========================================================

    def clear_all(self):

        self.wav_path.set("")

        self.csi_path.set("")

        self.status.set(
            "Ready for analysis"
        )


        for card in self.cards.values():

            card["prediction"].config(
                text="Awaiting analysis",
                fg="#687681"
            )

            card["confidence"].config(
                text=""
            )

            card["calibration"].config(
                text=""
            )

            card["status"].config(
                text=""
            )


            for widget in (
                card["probabilities"].winfo_children()
            ):

                widget.destroy()


    # ========================================================
    # FOOTER
    # ========================================================

    def build_footer(self):

        footer = tk.Frame(
            self.root,
            bg="#17324d",
            height=35
        )

        footer.pack(
            fill="x",
            side="bottom"
        )

        tk.Label(
            footer,
            textvariable=self.status,
            font=("Segoe UI", 9),
            fg="white",
            bg="#17324d"
        ).pack(
            side="left",
            padx=15,
            pady=7
        )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = LungBeatInterface(
        root
    )

    root.mainloop()
