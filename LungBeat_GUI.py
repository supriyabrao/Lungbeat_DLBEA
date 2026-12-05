import json
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
import final_classifier1 as backend

BG="#F4F7FB"
CARD="#FFFFFF"
TEXT="#152033"
MUTED="#667085"
BORDER="#D7DEE8"
PRIMARY="#176B87"
PRIMARY_DARK="#0F4F63"
SUCCESS="#18794E"
INFO="#2E6F95"
ERROR="#B42318"

class LungBeatGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("LungBeat-DLBEA")
        self.geometry("1280x900")
        self.minsize(1080,760)
        self.configure(bg=BG)

        self.wav=tk.StringVar()
        self.csi=tk.StringVar()
        self.status=tk.StringVar(value="Ready for analysis")
        self.summary=tk.StringVar(value="Select a WAV recording and click Analyze Recording.")

        self._build()

    def _build(self):
        root=tk.Frame(self,bg=BG)
        root.pack(fill="both",expand=True,padx=22,pady=22)

        head=tk.Frame(root,bg=PRIMARY)
        head.pack(fill="x",pady=(0,16))
        tk.Label(head,text="LungBeat-DLBEA",bg=PRIMARY,fg="white",
                 font=("Segoe UI",25,"bold")).pack(anchor="w",padx=24,pady=(20,2))
        tk.Label(head,text="Multi-Specialist Lung Sound Analysis System",
                 bg=PRIMARY,fg="#D9EEF5",
                 font=("Segoe UI",11)).pack(anchor="w",padx=24,pady=(0,20))

        inp=tk.Frame(root,bg=CARD,bd=1,relief="solid",
                     highlightbackground=BORDER,highlightthickness=1)
        inp.pack(fill="x",pady=(0,14))

        tk.Label(inp,text="INPUT",bg=CARD,fg=PRIMARY_DARK,
                 font=("Segoe UI",10,"bold")).grid(
                     row=0,column=0,columnspan=3,sticky="w",
                     padx=18,pady=(14,8))

        self._input_row(inp,1,"WAV recording",self.wav,"Browse WAV",self._wav)
        self._input_row(inp,2,"CSI image",self.csi,
                        "Browse CSI (optional)",self._csi)
        inp.columnconfigure(1,weight=1)

        bar=tk.Frame(inp,bg=CARD)
        bar.grid(row=3,column=0,columnspan=3,sticky="ew",padx=18,pady=(8,14))

        self.btn=ttk.Button(bar,text="Analyze Recording",
                            command=self.analyze)
        self.btn.pack(side="left")

        tk.Label(bar,textvariable=self.status,bg=CARD,fg=MUTED,
                 font=("Segoe UI",10)).pack(side="left",padx=14)

        stat=tk.Frame(root,bg="#EAF4F7",bd=1,relief="solid",
                      highlightbackground="#C6DFE7",highlightthickness=1)
        stat.pack(fill="x",pady=(0,14))

        tk.Label(stat,text="ANALYSIS STATUS",bg="#EAF4F7",
                 fg=PRIMARY_DARK,font=("Segoe UI",9,"bold")).pack(
                     anchor="w",padx=16,pady=(10,2))
        tk.Label(stat,textvariable=self.summary,bg="#EAF4F7",
                 fg=TEXT,font=("Segoe UI",11),wraplength=1100,
                 justify="left").pack(anchor="w",padx=16,pady=(0,10))

        area=tk.Frame(root,bg=BG)
        area.pack(fill="both",expand=True)

        self.canvas=tk.Canvas(area,bg=BG,highlightthickness=0)
        scr=ttk.Scrollbar(area,orient="vertical",command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scr.set)
        scr.pack(side="right",fill="y")
        self.canvas.pack(side="left",fill="both",expand=True)

        self.results=tk.Frame(self.canvas,bg=BG)
        self.win=self.canvas.create_window((0,0),window=self.results,anchor="nw")
        self.results.bind("<Configure>",
            lambda e:self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>",
            lambda e:self.canvas.itemconfigure(self.win,width=e.width))

        tk.Label(self.results,text="Analysis results will appear here.",
                 bg=BG,fg=MUTED,font=("Segoe UI",12)).pack(pady=60)

        tk.Label(root,text="Research output — not a clinical diagnosis",
                 bg=BG,fg=MUTED,font=("Segoe UI",9,"italic")).pack(
                     fill="x",pady=(10,0))

    def _input_row(self,parent,row,label,var,text,cmd):
        tk.Label(parent,text=label,bg=CARD,fg=TEXT,
                 font=("Segoe UI",10,"bold")).grid(
                     row=row,column=0,sticky="w",padx=(18,8),pady=6)
        ttk.Entry(parent,textvariable=var).grid(
            row=row,column=1,sticky="ew",padx=8,pady=6)
        ttk.Button(parent,text=text,command=cmd).grid(
            row=row,column=2,padx=(8,18),pady=6)

    def _wav(self):
        p=filedialog.askopenfilename(
            title="Select lung sound WAV",
            filetypes=[("WAV files","*.wav"),("All files","*.*")]
        )
        if p:self.wav.set(p)

    def _csi(self):
        p=filedialog.askopenfilename(
            title="Select CSI image",
            filetypes=[("Images","*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                       ("All files","*.*")]
        )
        if p:self.csi.set(p)

    def analyze(self):
        wav=Path(self.wav.get().strip())
        csi=Path(self.csi.get().strip()) if self.csi.get().strip() else None

        if not self.wav.get().strip():
            messagebox.showwarning("LungBeat-DLBEA","Please select a WAV recording.")
            return
        if not wav.exists():
            messagebox.showerror("LungBeat-DLBEA",f"WAV file not found:\n{wav}")
            return
        if csi and not csi.exists():
            messagebox.showerror("LungBeat-DLBEA",f"CSI image not found:\n{csi}")
            return

        self.btn.configure(state="disabled")
        self.status.set("Analyzing...")
        self.summary.set("Running specialist models...")

        threading.Thread(target=self._worker,args=(wav,csi),daemon=True).start()

    def _worker(self,wav,csi):
        report={"branches":{}}

        for name,fn in [
            ("obstructive",backend.run_obstructive),
            ("pleural",backend.run_pleural),
            ("restrictive_ild",backend.run_ild),
            ("vascular",backend.run_vascular),
            ("infectious",backend.run_infectious),
        ]:
            try:
                report["branches"][name]=fn(wav)
            except Exception as e:
                report["branches"][name]={"status":"ERROR","error":str(e)}

        if csi:
            try:
                report["branches"]["neoplastic"]=backend.run_neoplastic(csi)
            except Exception as e:
                report["branches"]["neoplastic"]={"status":"ERROR","error":str(e)}
        else:
            report["branches"]["neoplastic"]={
                "status":"NOT_RUN",
                "reason":"Neoplastic specialist requires a CSI image."
            }

        self.after(0,lambda:self.show(report))

    def show(self,report):
        self.btn.configure(state="normal")
        self.status.set("Analysis complete")

        for w in self.results.winfo_children():
            w.destroy()

        branches=report["branches"]
        done=sum(
            isinstance(branches.get(k),dict) and
            branches[k].get("status")!="ERROR"
            for k in ["obstructive","pleural","restrictive_ild","vascular","infectious"]
        )

        self.summary.set(
            f"Audio specialists completed: {done}/5  •  " +
            ("Neoplastic image specialist included"
             if branches["neoplastic"].get("status")!="NOT_RUN"
             else "Neoplastic image specialist not run")
        )

        grid=tk.Frame(self.results,bg=BG)
        grid.pack(fill="both",expand=True)

        cards=[
            ("OBSTRUCTIVE","obstructive"),
            ("PLEURAL","pleural"),
            ("RESTRICTIVE / ILD","restrictive_ild"),
            ("VASCULAR","vascular"),
            ("INFECTIOUS","infectious"),
            ("NEOPLASTIC","neoplastic")
        ]

        for i,(title,key) in enumerate(cards):
            self.card(grid,title,branches.get(key,{})).grid(
                row=i//2,column=i%2,sticky="nsew",padx=7,pady=7)

        for c in range(2):grid.columnconfigure(c,weight=1)

        tk.Button(
            self.results,text="Technical Details ▾",
            command=lambda:self.details(report),
            bg=CARD,fg=TEXT,relief="solid",
            font=("Segoe UI",10,"bold")
        ).grid(row=4,column=0,columnspan=2,sticky="ew",padx=7,pady=(12,20))

        grid.columnconfigure(0,weight=1)
        grid.columnconfigure(1,weight=1)

    def card(self,parent,title,r):
        f=tk.Frame(parent,bg=CARD,bd=1,relief="solid",
                   highlightbackground=BORDER,highlightthickness=1)

        tk.Label(f,text=title,bg=CARD,fg=PRIMARY_DARK,
                 font=("Segoe UI",10,"bold")).pack(
                     anchor="w",padx=18,pady=(14,0))

        if r.get("status")=="NOT_RUN":
            tk.Label(f,text="NOT RUN",bg="#EEF2F6",fg=MUTED,
                     font=("Segoe UI",8,"bold"),padx=8,pady=3).pack(
                         anchor="e",padx=18)
            tk.Label(f,text="CSI image required",bg=CARD,fg=TEXT,
                     font=("Segoe UI",18,"bold")).pack(
                         anchor="w",padx=18,pady=(18,6))
            tk.Label(f,text=r.get("reason",""),bg=CARD,fg=MUTED,
                     wraplength=500,justify="left").pack(
                         anchor="w",padx=18,pady=(0,18))
            return f

        if r.get("status")=="ERROR":
            tk.Label(f,text="ERROR",bg="#FDECEC",fg=ERROR,
                     font=("Segoe UI",8,"bold"),padx=8,pady=3).pack(
                         anchor="e",padx=18)
            tk.Label(f,text=str(r.get("error","")),bg=CARD,fg=ERROR,
                     wraplength=500,justify="left").pack(
                         anchor="w",padx=18,pady=20)
            return f

        calibrated=bool(r.get("calibrated",False))
        badge="CALIBRATED" if calibrated else "MODEL OUTPUT"

        tk.Label(f,text=badge,
                 bg="#E8F4EE" if calibrated else "#EEF2F6",
                 fg=SUCCESS if calibrated else MUTED,
                 font=("Segoe UI",8,"bold"),padx=8,pady=3).pack(
                     anchor="e",padx=18,pady=(0,2))

        prediction=str(r.get("prediction","Unknown")).replace("_"," ")
        probability=float(r.get("probability_percent",0))

        tk.Label(f,text=prediction,bg=CARD,fg=TEXT,
                 font=("Segoe UI",19,"bold")).pack(
                     anchor="w",padx=18,pady=(10,0))

        tk.Label(f,text=f"{probability:.2f}%",bg=CARD,fg=PRIMARY,
                 font=("Segoe UI",27,"bold")).pack(
                     anchor="w",padx=18,pady=(0,9))

        probs=r.get("probabilities_percent",{})
        for cls,val in probs.items():
            row=tk.Frame(f,bg=CARD)
            row.pack(fill="x",padx=18,pady=2)
            tk.Label(row,text=cls.replace("_"," "),bg=CARD,fg=MUTED).pack(side="left")
            tk.Label(row,text=f"{float(val):.2f}%",bg=CARD,fg=TEXT,
                     font=("Segoe UI",9,"bold")).pack(side="right")

        if calibrated:
            note="✓ Temperature Scaling"
            if r.get("temperature") is not None:
                note+=f"  •  T={float(r['temperature']):.6f}"
        else:
            note="ℹ Model probability"
            if r.get("ensemble"):
                note+="  •  5-fold ensemble"

        tk.Label(f,text=note,bg=CARD,
                 fg=SUCCESS if calibrated else INFO,
                 font=("Segoe UI",9,"bold")).pack(
                     anchor="w",padx=18,pady=(7,18))
        return f

    def details(self,report):
        win=tk.Toplevel(self)
        win.title("Technical Details")
        win.geometry("950x700")
        txt=tk.Text(win,font=("Consolas",9),wrap="word")
        txt.pack(fill="both",expand=True,padx=12,pady=12)
        txt.insert("1.0",json.dumps(report,indent=2))
        txt.configure(state="disabled")

if __name__=="__main__":
    LungBeatGUI().mainloop()
