# MAC Equine Intelligence Pro — local research edition

Windows 11, Python 3.12. Install Git and Python first. In PowerShell:

```powershell
git clone https://github.com/coopermsick-67/horse-model-money.git
cd horse-model-money
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/test_research.py
.\.venv\Scripts\python.exe scripts/research.py --help
```

See docs/experiment.md for the data contract. Use licensed data only. This is the offline research code, not the hosted service. No live feed, journal, scheduler, private data, or trained production model is included. No demonstrated betting edge. Tests are fictional plumbing tests, not evidence of profitability.
