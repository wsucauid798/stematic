# Stematic

Stematic is an application that enables you to separate songs into useful audio stems.

## Prerequisites

- 64-bit Windows 10 or 11
- PowerShell
- Python 3 with `venv` and `pip`, available as `python`
- An internet connection for initial dependency and model downloads
- Several gigabytes of free disk space for the environment, models, audio cache, and output

An NVIDIA GPU with a current driver is recommended. The application uses CUDA automatically when available and falls back to CPU otherwise.

## First-time setup

Open PowerShell in the project folder and run:

```powershell
.\scripts\setup.ps1
```

The setup script installs a project-managed Python 3.14 runtime, creates `.venv`, and installs the desktop, development, inference, and FFmpeg dependencies. It does not modify the system Python or system `PATH`.

Run the setup script again after changing dependencies in `pyproject.toml`.

## Run the application

```powershell
.\scripts\run.ps1
```

The first separation downloads the selected model, approximately 640 MB. Later runs reuse the local copy.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```
